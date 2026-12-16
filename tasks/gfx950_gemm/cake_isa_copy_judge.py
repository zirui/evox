"""Execute the HEIR parent and certified ISA edit with the same copy oracle."""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from heir import emit, read_plan
from isa_drain import approved_isa
from judge import digest, ordered_kernels, save
from primus_row_judge import dispatch, hip_device


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","edit","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--pci",required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir()
    parent=args.prior/"kernel.hsaco"
    site=json.loads(Path(__file__).with_name("cake_isa_corpus.json").read_text())["sites"]["copy"]
    if digest(args.prior/"kernel.hip.cpp")!=site["source_sha256"]:
        raise RuntimeError("unknown HEIR source")
    candidate,certificate=approved_isa(parent,args.edit,site)
    import torch
    hip,ptr=hip_device(torch,args.pci),ctypes.c_void_p
    arms={}
    for arm,binary in (("heir",parent),("isa",candidate)):
        module,fn=ptr(),ptr()
        if hip.hipModuleLoad(ctypes.byref(module),bytes(binary)) or hip.hipModuleGetFunction(ctypes.byref(fn),module,b"heir_gemm"):
            raise RuntimeError(f"cannot load {arm} artifact")
        arms[arm]=module,fn
    results=[]
    for (case,shift),(m,n) in zip((("development",0),("holdout",3031)),site["logical_shapes"],strict=True):
        plan=read_plan(args.prior/"plan.json")
        plan["grid"][1]=m//32
        buffers={b:{"shape":[m,n],"access":a} for b,a in (("X","read"),("Y","write"))}
        if sha256(emit(plan,(m,n),buffers).encode()).hexdigest()!=site["source_sha256"]:
            raise RuntimeError("launch is not covered by the same generated program")
        count=m*n
        x=(torch.arange(count,device="cuda",dtype=torch.int32)+shift).to(torch.int16)
        expected=x.clone()
        guard=torch.full((count+16,),-1721,dtype=torch.int16,device="cuda")
        y=guard[8:-8]
        traces,observations={},{}
        activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
        for arm,(_,fn) in arms.items():
            y.copy_(x.bitwise_not())
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=activities) as profiler:
                dispatch(torch,hip,fn,plan["grid"],plan["block"],ptr(x.data_ptr()),ptr(y.data_ptr()))
                torch.cuda.synchronize()
            trace=out/(f"{case}-{arm}.json")
            profiler.export_chrome_trace(str(trace))
            events=ordered_kernels(json.loads(trace.read_text())["traceEvents"])
            if len(events)!=1 or "heir_gemm" not in events[0]["name"]:
                raise RuntimeError(f"missing or extra dispatch in {case}/{arm}")
            if not torch.equal(y,expected) or not torch.equal(x,expected) or not bool(((guard[:8]==-1721)&(guard[-8:]==-1721)).all()):
                raise RuntimeError(f"bit pattern or guard failure in {case}/{arm}")
            traces[arm]={"trace_sha256":digest(trace),"symbol":events[0]["name"]}
            observations[arm]=[]
        # Compare the two accepted arms with identical device events and order rotation.
        for i in range(24):
            for arm in (("heir","isa") if i%2==0 else ("isa","heir")):
                start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(32):
                    dispatch(torch,hip,arms[arm][1],plan["grid"],plan["block"],ptr(x.data_ptr()),ptr(y.data_ptr()))
                end.record()
                end.synchronize()
                if i>=4:
                    observations[arm].append(start.elapsed_time(end)*1000/32)
        results.append({"case":case,"shape":[m,n],"bitwise":True,"launch":plan["grid"],"traces":traces,
                        "kernel_us":observations,"median_us":{a:median(t) for a,t in observations.items()}})
    for module,_ in arms.values():
        if hip.hipModuleUnload(module):
            raise RuntimeError("cannot unload ISA probe")
    save(out/"result.json",{"cases":results,"pci":args.pci,"parent_sha256":site["parent_sha256"],"candidate_sha256":digest(candidate),
                            "certificate_sha256":certificate,"machine_verified":False,"production_eligible":False})


if __name__=="__main__":
    main()
