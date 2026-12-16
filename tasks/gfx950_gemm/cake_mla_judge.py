"""Capture native MLA decode and replay checked paged BF16 schedules."""
import argparse
import ctypes
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path

from judge import digest, ordered_kernels, save
from primus_row_judge import build_kernel, dispatch, hip_device
from row_ir import bind_paged_mla, emit_row


# One request may reference another request's read-only prefix page.
CASES = (
    {"case":"development","pages":12,"page_size":16,"heads":16,
     "offsets":[0,3,6,7],"indices":[5,1,7,5,9,3,0],"last":[3,16,9],"seed":771},
    {"case":"holdout","pages":16,"page_size":16,"heads":16,
     "offsets":[0,2,6,8,9],"indices":[8,1,8,14,6,3,7,5,12],"last":[1,15,16,1],"seed":1201},
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pci",required=True)
    parser.add_argument("--capture",type=Path,help="frozen successful native capture")
    parser.add_argument("--ab",type=Path,help="successful compiler A/B result for the MLA corpus")
    args = parser.parse_args()
    if bool(args.capture)!=bool(args.ab):
        parser.error("--capture and --ab must be supplied together")
    out = args.output.resolve()
    out.mkdir()
    import torch
    from aiter.mla import mla_decode_fwd

    hip = hip_device(torch,args.pci)
    backend_sha = digest(Path(inspect.getfile(mla_decode_fwd)))
    plan = {"operations":["paged_prefix","dot_sum","online_max_sum"],"waves":2,"width":576}
    frozen, admitted = {}, {}
    if args.capture:
        corpus_path = Path(__file__).with_name("cake_mla_corpus.json")
        corpus = json.loads(corpus_path.read_text())
        capture, ab = (json.loads(f.read_text()) for f in (args.capture,args.ab))
        if (digest(args.capture)!=corpus["capture_sha256"] or backend_sha!=capture["backend_sha256"]
                or not ab["passed"] or ab["corpus_sha256"]!=digest(corpus_path)):
            raise RuntimeError("unattested capture, native backend, or A/B corpus")
        frozen = {c["case"]:c for c in capture["cases"]}
        reports = {r["id"]:r for r in ab["results"]["candidate"] if r["passes"] and r["accepted"]}
        for item in corpus["cases"]:
            label = item["split"]
            case = frozen[label]
            if (item["shape"]!=[len(case["last"]),case["heads"],case["pages"],case["page_size"]]
                    or any(item[k]!=case[k] for k in ("offsets","indices","last"))):
                raise RuntimeError("A/B corpus does not bind the frozen page tables")
            admitted[label] = reports[item["id"]]
        code = emit_row(plan)
        if any(sha256(code.encode()).hexdigest()!=r["source_sha256"] for r in admitted.values()):
            raise RuntimeError("compiled source differs from A/B evaluation")
        module,fn,artifact = build_kernel(hip,out,code,"heir_mla")
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    results = []
    scale = 576**-0.5
    for case in CASES:
        n,p,h = case["pages"],case["page_size"],case["heads"]
        offsets,indices,last = case["offsets"],case["indices"],case["last"]
        batch = len(last)
        rng = torch.Generator().manual_seed(case["seed"])
        q = (torch.randn(batch,h,576,generator=rng)*.25).bfloat16()
        kv = (torch.randn(n,p,1,576,generator=rng)*.25).bfloat16()
        expected, token_ptr, token_indices = [], [0], []
        for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
            kv[indices[b-1],last[i]:].fill_(8)
        for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
            tokens=(b-a-1)*p+last[i]
            token_indices.extend(indices[a+t//p]*p+t%p for t in range(tokens))
            token_ptr.append(len(token_indices))
            x = kv[indices[a:b]].reshape(-1,576)[:tokens].double()
            expected.append(((q[i].double()@x.T*scale).softmax(-1)@x[:,:512]).bfloat16())
        expected = torch.stack(expected)
        inputs = [sha256(t.view(torch.uint8).numpy()).hexdigest() for t in (q,kv)]
        q,kv = q.cuda(),kv.cuda()
        qo,ko,ki,tail = (torch.tensor(v,dtype=torch.int32,device="cuda") for v in
                         (list(range(batch+1)),token_ptr,token_indices,[1]*batch))
        native_kv = kv.view(n*p,1,1,576)
        y = q.new_empty((batch,h,512))
        record = {**case,"q_shape":list(q.shape),"q_stride":list(q.stride()),"kv_shape":list(kv.shape),
                  "kv_stride":list(kv.stride()),"qkv_sha256":inputs,"scale":scale,
                  "logical_lengths":[(b-a-1)*p+t for (a,b,t) in zip(offsets,offsets[1:],last)],
                  "native_binding":{"page_size":1,"kv_shape":list(native_kv.shape),"offsets":token_ptr,"indices":token_indices}}
        arms = {"native":lambda:mla_decode_fwd(q,native_kv,y,qo,ko,ki,tail,1,page_size=1,nhead_kv=1,sm_scale=scale)}
        if frozen:
            if any(frozen[case["case"]].get(k)!=v for k,v in record.items()):
                raise RuntimeError("input metadata or bytes differ from the frozen native capture")
            binding = bind_paged_mla(plan,(batch,h,n,p),offsets,indices,last)
            if binding!=admitted[case["case"]]["binding"] or binding["lengths"]!=record["logical_lengths"]:
                raise RuntimeError("runtime binding differs from A/B evaluation")
            device_tables = [torch.tensor(values,dtype=torch.int32,device="cuda") for values in (offsets,indices,last)]
            ptr=ctypes.c_void_p
            arms["heir"] = lambda:dispatch(torch,hip,fn,binding["grid"],binding["block"],
                                           *(ptr(t.data_ptr()) for t in (q,kv,y,*device_tables)),ctypes.c_uint(p))
            record["binding"] = binding
        native = None
        for arm,call in arms.items():
            call()
            y.fill_(float("nan"))
            torch.cuda.synchronize()
            trace = out/(f"mla-{case['case']}-{arm}.json")
            with torch.profiler.profile(activities=activities) as profile:
                call()
                torch.cuda.synchronize()
            profile.export_chrome_trace(str(trace))
            kernels = ordered_kernels(json.loads(trace.read_text())["traceEvents"])
            names = [k["name"] for k in kernels]
            if (arm=="native" and not any("mla_dec_stage1" in s for s in names)
                    or arm=="heir" and sum("heir_mla" in s for s in names)!=1):
                raise RuntimeError(f"missing {arm} MLA dispatch")
            actual = y.cpu()
            torch.testing.assert_close(actual,expected,atol=.01,rtol=.01)
            if arm=="native":
                native = actual
            else:
                torch.testing.assert_close(actual,native,atol=.01,rtol=.01)
            record.update({f"{arm}_trace_sha256":digest(trace),f"{arm}_symbols":names,
                           f"{arm}_device_sum_us":sum(k["dur"] for k in kernels),
                           f"{arm}_max_abs":float((actual.float()-expected.float()).abs().max())})
        if [sha256(t.cpu().view(torch.uint8).numpy()).hexdigest() for t in (q,kv)] != inputs:
            raise RuntimeError("operator changed input bytes")
        results.append(record)
    save(out/"result.json",{"backend":"aiter.mla.mla_decode_fwd","aiter":version("amd-aiter"),"pci":args.pci,
                            "backend_sha256":backend_sha,"cases":results,"artifact":artifact if frozen else None,
                            "scope":"real ROCm operator, deterministic synthetic BF16 Q/KV, not model traffic",
                            "eligible":False,"machine_verified":False})
    if frozen and hip.hipModuleUnload(module):
        raise RuntimeError("HIP unload failed")


if __name__ == "__main__":
    main()
