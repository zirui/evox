"""Bounded gfx950 BF16 row schedules with a shared FP32 reduction lowering."""
from heir import bf16_rows, require


def bind_row(plan, shape):
    """Derive launch and relative buffer bounds before binding any device pointers."""
    emit_row(plan)
    ops, width = plan["operations"], plan["width"]
    require(ops[0]!="paged_prefix", "unsupported_ir", "op=paged_prefix requires CSR binding")
    require(ops[0]!="prefix_commit", "unsupported_ir", "op=prefix_commit requires commit binding")
    attention = ops[0] == "causal_prefix"
    op = ops[0] if attention else "square_sum"
    require(type(shape) in (list,tuple) and len(shape)==(4 if attention else 1)
            and all(type(x) is int and x>0 for x in shape), "launch_view", f"op={op} shape={shape}")
    if attention:
        batch, length, heads, kv = shape
        require(heads%kv==0 and max(batch,heads)<2**16, "launch_view", f"op={op} shape={shape} grid/head ratio")
        mfma = "mfma_tile16x32" in ops
        grid = ((length+15)//16 if mfma else length,heads,batch)
        qrows, kvrows = batch*length*heads, batch*length*kv
        views = (("Q",qrows,"dot_sum.load",8 if mfma else 1),
                 ("K",kvrows,"dot_sum.load",8 if mfma else 1),
                 ("V",kvrows,"online_max_sum.load",1), ("Y",qrows,"online_max_sum.store",1))
    else:
        rows, = shape
        grid = (rows,1,1)
        vector = 8 if ops[0]=="vec8" else 1
        views = (("X",rows,"square_sum.load",vector),("gamma",1,"rms_scale.load",vector),
                 ("Y",rows,"rms_scale.store",vector))
    bounds = {b:bf16_rows(b,(r,width),0,r,width,op=o,vector=v) for b,r,o,v in views}
    if "save_inv_rms" in ops:
        bounds["inv"] = [0,4*shape[0]]
    return {"grid":list(grid),"block":[64*plan["waves"],1,1],"byte_bounds":bounds}


def bind_paged_mla(plan, shape, offsets, indices, last):
    """Bind one query per request to read-only CSR pages; final-page rows are bounded separately."""
    emit_row(plan)
    require(plan["operations"]==["paged_prefix","dot_sum","online_max_sum"], "unsupported_ir", "op=paged_prefix")
    require(type(shape) in (list,tuple) and len(shape)==4 and all(type(v) is int and v>0 for v in shape),
            "page_view", "op=paged_prefix expected [batch,heads,pages,page_size]")
    batch, heads, pages, p = shape
    require(p in (1,16) and max(batch,heads)<2**16, "page_view", "op=paged_prefix unsupported page/grid geometry")
    require(all(type(v) in (list,tuple) and all(type(x) is int for x in v) for v in (offsets,indices,last)),
            "page_view", "op=paged_prefix table values must be integers")
    require(len(offsets)==batch+1 and offsets[0]==0 and offsets[-1]==len(indices)
            and len(indices)*p<2**31 and all(a<b for a,b in zip(offsets,offsets[1:])),
            "page_view", "op=paged_prefix invalid CSR offsets or empty history")
    require(len(last)==batch, "page_view", "op=paged_prefix one tail length per request")
    pool = (pages*p,576)
    bounds = {"Q":bf16_rows("Q",(batch*heads,576),0,batch*heads,576,op="dot_sum.load"),
              "Y":bf16_rows("Y",(batch*heads,512),0,batch*heads,512,op="online_max_sum.store"),
              "KV":bf16_rows("KV",pool,0,pages*p,576,op="paged_prefix.bind")}
    lengths = []
    for req,(a,b,tail) in enumerate(zip(offsets,offsets[1:],last)):
        require(1<=tail<=p, "page_view", f"op=paged_prefix req={req} tail={tail} page_size={p}")
        for slot in range(a,b):
            bf16_rows("KV",pool,indices[slot]*p,tail if slot==b-1 else p,576,
                      op=f"paged_prefix.load req={req} slot={slot}",code="page_view")
        lengths.append((b-a-1)*p+tail)
    return {"grid":[1,heads,batch],"block":[64*plan["waves"],1,1],"byte_bounds":bounds,"lengths":lengths}


def bind_paged_commit(plan, shape, offsets, indices, last, before, commit, loc):
    """Check one write per committed token and preserve all supplied live prefixes."""
    emit_row(plan)
    require(plan["operations"]==["prefix_commit"], "unsupported_ir", "op=prefix_commit")
    reader = {**plan,"operations":["paged_prefix","dot_sum","online_max_sum"]}
    decode = bind_paged_mla(reader,shape,offsets,indices,last)
    batch, _, pages, p = shape
    require(all(type(xs) in (list,tuple) and len(xs)==batch and all(type(v) is int for v in xs)
                for xs in (before,commit)), "commit_view", "op=prefix_commit invalid length tables")
    require(type(loc) in (list,tuple) and len(loc)==batch and all(type(xs) in (list,tuple) and xs for xs in loc),
            "commit_view", "op=prefix_commit expected nonempty location rows")
    draft = len(loc[0])
    require(all(len(xs)==draft and all(type(v) is int for v in xs) for xs in loc),
            "commit_view", "op=prefix_commit invalid location table")
    protected = {}
    for req,(old,count,new) in enumerate(zip(before,commit,decode["lengths"])):
        require(old>=0 and 0<=count<=draft and old+count==new,
                "commit_view", f"op=prefix_commit req={req} before={old} commit={count} after={new} draft={draft}")
        for j in range(0,old,p):
            page = indices[offsets[req]+j//p]
            protected[page] = max(protected.get(page,0),min(p,old-j))
    slots, taken = [], set()
    for req,num in enumerate(commit):
        for j,slot in enumerate(loc[req]):
            if j>=num:
                slots.append(0)
                continue
            t = before[req]+j
            expected = indices[offsets[req]+t//p]*p+t%p
            op = f"prefix_commit.store req={req} draft_row={j} slot={slot}"
            detail = "op="+op
            require(slot>0, "commit_view", detail+" reserved or negative slot")
            bf16_rows("KV",(pages*p,576),slot,1,576,op=op,vector=8,code="commit_view")
            require(slot==expected, "commit_view", detail+f" expected append slot={expected}")
            require(slot%p>=protected.get(slot//p,0), "commit_view", detail+" overlaps live prefix")
            require(slot not in taken, "commit_view", detail+" duplicate active writer")
            taken.add(slot)
            slots.append(slot)
    bounds={b:bf16_rows(b,(len(slots),w),0,len(slots),w,op="prefix_commit.load",vector=8)
            for b,w in (("latent",512),("rope",64))}
    return {"grid":[len(slots),1,1],"block":[64*plan["waves"],1,1],"byte_bounds":bounds,
            "write_slots":slots,"decode":decode}


def check_kv_handoff(steps):
    """Check the host obligations for a single cross-stream release/acquire edge."""
    require(type(steps) is list and len(steps)==4 and all(type(r) is list and len(r)==5 for r in steps)
            and [r[0] for r in steps]==["write","record","wait","read"],
            "handoff_view", "op=kv_handoff expected write -> record -> wait -> read")
    for op,stream,layer,epoch,_ in steps:
        require(type(stream) is str and bool(stream) and all(type(x) is int and x>=0 for x in (layer,epoch)),
                "handoff_view", f"op={op} invalid stream/layer/epoch")
    write,record,wait,read = steps
    require(write[1]!=read[1], "handoff_view", "op=kv_handoff expected distinct streams")
    require(write[4] is None and read[4] is None, "handoff_view", "op=kv_handoff only record/wait carry event slots")
    require(record[1]==write[1], "handoff_view", "op=record wrong producer stream")
    require(wait[1]==read[1], "handoff_view", "op=wait wrong consumer stream")
    require(record[2:4]==write[2:4], "handoff_view", "op=record layer/epoch differs from write")
    require(wait[2:4]==read[2:4], "handoff_view", "op=wait layer/epoch differs from read")
    require(all(type(r[4]) is int and r[4]>=0 for r in (record,wait)) and record[2:]==wait[2:],
            "handoff_view", "op=wait event token differs from record")
    return {"producer":write[1],"consumer":read[1],"layer":write[2],"epoch":write[3],"slot":record[4]}


def emit_row(plan):
    if (type(plan) is not dict or set(plan) != {"operations", "waves", "width"} or type(plan["operations"]) is not list
            or type(plan["waves"]) is not int
            or plan["waves"] not in (1, 2, 4) or type(plan["width"]) is not int
            or not 1 <= plan["width"] <= 8192):
        raise ValueError("row_ir: invalid geometry")
    waves, width = plan["waves"], plan["width"]
    if plan["operations"] == ["prefix_commit"] and width==576:
        body = r'''
using packed8 = uint16_t __attribute__((ext_vector_type(8), may_alias));
extern "C" __global__ __launch_bounds__(THREADS)
void heir_mla_commit(const packed8* latent,const packed8* rope,packed8* kv,const int* slot) {
  const unsigned row=blockIdx.x, dst=slot[row];
  if (!dst) return;
  for (unsigned c=threadIdx.x; c<72; c+=THREADS)
    kv[dst*72+c]=c<64 ? latent[row*64+c] : rope[row*8+c-64];
}
'''
    elif plan["operations"] == ["square_sum", "rms_scale"]:
        body = r'''
extern "C" __global__ __launch_bounds__(THREADS)
void heir_rms(const uint16_t* x, const uint16_t* gamma, uint16_t* out, float eps) {
  const unsigned t=threadIdx.x, row=blockIdx.x*WIDTH;
  __shared__ float partial[WAVES];
  float ss=0;
  for (unsigned i=t; i<WIDTH; i+=THREADS) {
    float a=bf(x[row+i]); ss+=a*a;
  }
  float factor=rsqrtf(sum(ss,partial)/WIDTH+eps);
  for (unsigned i=t; i<WIDTH; i+=THREADS) out[row+i]=bits(bf(x[row+i])*factor*bf(gamma[i]));
}
'''
    elif plan["operations"][1:]==["dot_sum","online_max_sum"] and (plan["operations"][0],width) in (
            ("causal_prefix",64),("causal_prefix",128),("paged_prefix",576)):
        body = r'''
extern "C" __global__ __launch_bounds__(THREADS)
void heir_gqa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
              unsigned length, unsigned kv_heads) {
  // Equal Q/K lengths in contiguous BSHD; query and KV heads may differ.
  const unsigned t=threadIdx.x, p=blockIdx.x, h=blockIdx.y, b=blockIdx.z;
  const unsigned head=(h/(gridDim.y/kv_heads)), qi=((b*length+p)*gridDim.y+h)*WIDTH;
  __shared__ float partial[WAVES];
  float mx=-INFINITY, denom=0, acc[(WIDTH+THREADS-1)/THREADS]={};
  for (unsigned s=0; s<=p; ++s) {
    const unsigned at=((b*length+s)*kv_heads+head)*WIDTH;
    float dot=0;
    for (unsigned i=t; i<WIDTH; i+=THREADS) dot+=bf(q[qi+i])*bf(k[at+i]);
    const float score=sum(dot,partial)*rsqrtf(float(WIDTH)), next=fmaxf(mx,score);
    const float keep=expf(mx-next), add=expf(score-next);
    denom=denom*keep+add;
    for (unsigned i=t; i<WIDTH; i+=THREADS) acc[i/THREADS]=acc[i/THREADS]*keep+add*bf(v[at+i]);
    mx=next;
  }
  for (unsigned i=t; i<WIDTH; i+=THREADS) out[qi+i]=bits(acc[i/THREADS]/denom);
}
'''
        if plan["operations"][0]=="paged_prefix":
            # Same per-token online update; only addressing and output extent change.
            body = body.replace("heir_gqa", "heir_mla").replace(
                "const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,\n              unsigned length, unsigned kv_heads",
                "const uint16_t* q, const uint16_t* kv, uint16_t* out, const int* offsets,\n              const int* indices, const int* last, unsigned page_size").replace(
                "// Equal Q/K lengths in contiguous BSHD; query and KV heads may differ.\n  "
                "const unsigned t=threadIdx.x, p=blockIdx.x, h=blockIdx.y, b=blockIdx.z;\n  "
                "const unsigned head=(h/(gridDim.y/kv_heads)), qi=((b*length+p)*gridDim.y+h)*WIDTH;",
                "const unsigned t=threadIdx.x, b=blockIdx.z, head=b*gridDim.y+blockIdx.y;\n  "
                "const unsigned start=offsets[b], length=(offsets[b+1]-start-1u)*page_size+last[b], qi=head*WIDTH;").replace(
                "s<=p; ++s", "s<length; ++s").replace(
                "((b*length+s)*kv_heads+head)*WIDTH", "(indices[start+s/page_size]*page_size+s%page_size)*WIDTH").replace(
                "bf(k[at+i])", "bf(kv[at+i])").replace(
                "i<WIDTH; i+=THREADS) acc[i/THREADS]=acc[i/THREADS]*keep+add*bf(v[at+i])",
                "i<512; i+=THREADS) acc[i/THREADS]=acc[i/THREADS]*keep+add*bf(kv[at+i])").replace(
                "i<WIDTH; i+=THREADS) out[qi+i]", "i<512; i+=THREADS) out[head*512+i]")
    elif plan["operations"] in (["vec8", "square_sum", "rms_scale"],
                                ["vec8", "square_sum", "rms_scale", "save_inv_rms"]) and width % (512*waves) == 0:
        body = r'''
using packed8 = uint16_t __attribute__((ext_vector_type(8), may_alias));
extern "C" __global__ __launch_bounds__(THREADS)
void heir_rms(const packed8* x, const packed8* gamma, packed8* out, float eps@@INV_ARG@@) {
  constexpr unsigned chunks=WIDTH/(8*THREADS);
  const unsigned t=threadIdx.x, row=blockIdx.x*(WIDTH/8);
  __shared__ float partial[WAVES];
  packed8 saved[chunks];
  float ss=0;
  #pragma unroll
  for (unsigned j=0; j<chunks; ++j) {
    saved[j]=x[row+t+j*THREADS];
    #pragma unroll
    for (int i=0; i<8; ++i) { float a=bf(saved[j][i]); ss+=a*a; }
  }
  float factor=rsqrtf(sum(ss,partial)/WIDTH+eps);@@INV_STORE@@
  #pragma unroll
  for (unsigned j=0; j<chunks; ++j) {
    const packed8 g=gamma[t+j*THREADS];
    packed8 y;
    #pragma unroll
    for (int i=0; i<8; ++i) y[i]=bits(bf(saved[j][i])*factor*bf(g[i]));
    out[row+t+j*THREADS]=y;
  }
}
'''
        save_inv = "save_inv_rms" in plan["operations"]
        body = body.replace("@@INV_ARG@@", ", float* inv" if save_inv else "").replace(
            "@@INV_STORE@@", "\n  if (t==0) inv[blockIdx.x]=factor;" if save_inv else "")
    elif plan["operations"] == ["causal_prefix", "kv_tile16", "dot_sum", "online_max_sum"] and (waves,width) == (2,128):
        body = r'''
extern "C" __global__ __launch_bounds__(THREADS)
void heir_gqa(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
              unsigned length, unsigned kv_heads) {
  constexpr unsigned tile=16, lanes_per_key=8;
  const unsigned t=threadIdx.x, p=blockIdx.x, h=blockIdx.y, b=blockIdx.z;
  const unsigned slot=t/lanes_per_key, lane=t%lanes_per_key;
  const unsigned head=h/(gridDim.y/kv_heads), qi=((b*length+p)*gridDim.y+h)*WIDTH;
  __shared__ float weights[tile], stats[2];
  float qreg[WIDTH/lanes_per_key], mx=-INFINITY, denom=0, acc=0;
  #pragma unroll
  for (unsigned j=0; j<WIDTH/lanes_per_key; ++j) qreg[j]=bf(q[qi+j*lanes_per_key+lane]);
  for (unsigned first=0; first<=p; first+=tile) {
    const unsigned key=first+slot;
    const unsigned at=((b*length+key)*kv_heads+head)*WIDTH;
    float dot=0;
    if (key<=p) {
      #pragma unroll
      for (unsigned j=0; j<WIDTH/lanes_per_key; ++j) dot=fmaf(qreg[j],bf(k[at+j*lanes_per_key+lane]),dot);
    }
    #pragma unroll
    for (int d=4; d; d/=2) dot+=__shfl_down(dot,d,lanes_per_key);
    if (lane==0) weights[slot]=key<=p ? dot*rsqrtf(float(WIDTH)) : -INFINITY;
    __syncthreads();
    if (t<tile) {
      float score=weights[t], next=score;
      #pragma unroll
      for (int d=8; d; d/=2) next=fmaxf(next,__shfl_xor(next,d,tile));
      next=fmaxf(mx,next);
      float prob=expf(score-next), z=prob;
      weights[t]=prob;
      #pragma unroll
      for (int d=8; d; d/=2) z+=__shfl_xor(z,d,tile);
      if (t==0) { stats[0]=next; stats[1]=z; }
    }
    __syncthreads();
    const float keep=expf(mx-stats[0]);
    denom=denom*keep+stats[1];
    acc*=keep;
    for (unsigned j=0; j<tile && first+j<=p; ++j) {
      const unsigned atv=((b*length+first+j)*kv_heads+head)*WIDTH+t;
      acc=fmaf(weights[j],bf(v[atv]),acc);
    }
    mx=stats[0];
    __syncthreads();
  }
  out[qi+t]=bits(acc/denom);
}
'''
    elif (plan["operations"] == ["causal_prefix", "mfma_tile16x32", "online_max_sum", "bf16_probability"]
          and waves == 1 and width in (64,128)):
        body = r'''
using f4 = float __attribute__((ext_vector_type(4)));
using b8 = __bf16 __attribute__((ext_vector_type(8)));
using u8 = uint16_t __attribute__((ext_vector_type(8), may_alias));
__device__ __forceinline__ f4 mma(u8 a,u8 b,f4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(b8,a),__builtin_bit_cast(b8,b),c,0,0,0);
}
extern "C" __global__ __launch_bounds__(64)
void heir_gqa(const uint16_t* q,const uint16_t* k,const uint16_t* v,uint16_t* out,
              unsigned length,unsigned kv_heads) {
  const unsigned lane=threadIdx.x, col=lane%16, packed=8*(lane/16), row=4*(lane/16);
  const unsigned h=blockIdx.y, b=blockIdx.z, head=h/(gridDim.y/kv_heads), base=16*blockIdx.x;
  const unsigned q_stride=gridDim.y*WIDTH, kv_stride=kv_heads*WIDTH;
  q+=b*length*q_stride+h*WIDTH; out+=b*length*q_stride+h*WIDTH;
  k+=b*length*kv_stride+head*WIDTH; v+=b*length*kv_stride+head*WIDTH;
  __shared__ float logits[16][32], maxes[16], sums[16], scales[16];
  __shared__ __align__(16) uint16_t prob[16][32];
  u8 qr[WIDTH/32];
  #pragma unroll
  for (unsigned m=0; m<WIDTH/32; ++m) qr[m]=base+col<length ? *reinterpret_cast<const u8*>(q+(base+col)*q_stride+32*m+packed) : u8{};
  f4 acc[WIDTH/16]={};
  if (lane<16) { maxes[lane]=-INFINITY; sums[lane]=0; }
  __syncthreads();
  for (unsigned first=0; first<=base+15 && first<length; first+=32) {
    #pragma unroll
    for (unsigned half=0; half<2; ++half) {
      f4 score={};
      const unsigned key=first+16*half+col;
      if (first+16*half<length) {
        #pragma unroll
        for (unsigned m=0; m<WIDTH/32; ++m) {
          const u8 kr=key<length ? *reinterpret_cast<const u8*>(k+key*kv_stride+32*m+packed) : u8{};
          score=mma(qr[m],kr,score);
        }
      }
      #pragma unroll
      for (unsigned j=0; j<4; ++j)
        logits[row+j][16*half+col]=(key<length && key<=base+row+j) ? score[j]*rsqrtf(float(WIDTH)) : -INFINITY;
    }
    __syncthreads();
    for (unsigned r=lane/32; r<16; r+=2) {
      const unsigned s=lane%32;
      float score=logits[r][s], next=score;
      #pragma unroll
      for (int d=16; d; d/=2) next=fmaxf(next,__shfl_xor(next,d,32));
      const float old=maxes[r];
      const bool active=base+r<length;
      next=fmaxf(old,next);
      const float keep=active ? expf(old-next) : 0.f;
      float p=active ? expf(score-next) : 0.f, z=p;
      prob[r][s]=bits(p);
      #pragma unroll
      for (int d=16; d; d/=2) z+=__shfl_xor(z,d,32);
      if (!s) { maxes[r]=next; sums[r]=sums[r]*keep+z; scales[r]=keep; }
    }
    __syncthreads();
    const u8 p=*reinterpret_cast<const u8*>(&prob[col][packed]);
    #pragma unroll
    for (unsigned c=0; c<WIDTH/16; ++c) {
      u8 values;
      #pragma unroll
      for (unsigned j=0; j<8; ++j) {
        const unsigned s=first+packed+j;
        values[j]=s<length ? v[s*kv_stride+16*c+col] : 0;
      }
      const f4 decay={scales[row],scales[row+1],scales[row+2],scales[row+3]};
      acc[c]=mma(p,values,acc[c]*decay);
    }
    __syncthreads();
  }
  #pragma unroll
  for (unsigned c=0; c<WIDTH/16; ++c)
    #pragma unroll
    for (unsigned j=0; j<4; ++j)
      if (base+row+j<length) out[(base+row+j)*q_stride+16*c+col]=bits(acc[c][j]/sums[row+j]);
}
'''
    else:
        raise ValueError("row_ir: unsupported operation sequence or geometry")
    return f"#define WAVES {waves}\n#define THREADS {64*waves}\n#define WIDTH {width}\n" + r'''
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx950__)
#error expected gfx950
#endif
__device__ __forceinline__ float bf(uint16_t v) { return float(__builtin_bit_cast(__bf16,v)); }
__device__ __forceinline__ uint16_t bits(float v) {
  uint32_t x=__builtin_bit_cast(uint32_t,v);
  return uint16_t((x+0x7fff+((x>>16)&1))>>16);
}
__device__ __forceinline__ float sum(float x,float* partial) {
  // All waves participate, even when a lane owns no columns.
  for (int d=32; d; d/=2) x+=__shfl_down(x,d,64);
  if constexpr (WAVES==1) return __shfl(x,0,64);
  if (threadIdx.x%64==0) partial[threadIdx.x/64]=x;
  __syncthreads();
  float total=0;
  for (unsigned w=0; w<WAVES; ++w) total+=partial[w];
  __syncthreads();  // No writer can reuse scratch while another wave still reads it.
  return total;
}
''' + body
