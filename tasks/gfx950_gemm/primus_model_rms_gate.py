"""Check the frozen Llama final-RMS experiment, not a production promotion gate."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def compare(reference, candidate, traced, markers, kernels, pid):
    records = (reference,candidate,traced)
    if [(r["arm"],r["profiled"]) for r in records] != [("reference",False),("candidate",False),("candidate",True)]:
        raise ValueError("expected two unprofiled timing arms and an independent candidate trace")
    keys = ("hooked","weight_identity","frozen_sha256","dataset_helper_sha256","te_extension_sha256","recipe")
    if any(r.get(k)!=reference.get(k) for r in records for k in keys) or traced["artifact"]!=candidate["artifact"]:
        raise ValueError("model, runtime or candidate identity differs")
    recipe = reference.get("recipe",{"seq_length":512,"train_iters":4,"seed":None,"route":"heir"})
    nsteps, route = recipe["train_iters"], recipe["route"]
    if (type(nsteps) is not int or not 2<=nsteps<=64
            or (recipe["seq_length"],route) not in ((512,"heir"),(256,"fallback"))):
        raise ValueError("unexpected frozen recipe")
    if reference["hooked"] != ["module.module.decoder.final_layernorm"]:
        raise ValueError("unexpected model replacement scope")
    for r in records:
        steps = r["steps"]
        active = r["arm"]=="candidate"
        expected = {"forward":int(active and route=="heir"),"backward":int(active and route=="heir"),
                    "fallback":int(active and route=="fallback")}
        if len(steps)!=nsteps or r["calls"]!={k:v*nsteps for k,v in expected.items()}:
            raise ValueError("incomplete model execution")
        for i,s in enumerate(steps,1):
            if (s["calls"]!={k:v*i for k,v in expected.items()}
                    or not all(math.isfinite(s[k]) for k in ("loss","grad_norm","wall_ms")) or s["wall_ms"]<=0):
                raise ValueError(f"invalid training step {i}")

    steps = []
    exclusive = set()
    agents = set()
    for i in range(1,nsteps+1):
        groups = {}
        phases = ("forward","backward") if route=="heir" else ("fallback",)
        labels = [("step",f"llama-pair-step-{i}")] + [(p,f"heir-final-rms-{p}-{i}") for p in phases]
        for phase,label in labels:
            matches = [m for m in markers if m["Function"]==label and m["Process_Id"]==pid
                       and m["Domain"]=="MARKER_CORE_RANGE_API"]
            if len(matches)!=1:
                raise ValueError(f"missing or duplicate marker {label}")
            lo,hi = (int(matches[0][k]) for k in ("Start_Timestamp","End_Timestamp"))
            rows = [r for r in kernels if lo<=int(r["Start_Timestamp"])<int(r["End_Timestamp"])<=hi]
            ids={r["Dispatch_Id"] for r in rows}
            if not rows or len(ids)!=len(rows):
                raise ValueError(f"missing or duplicate dispatch in {label}")
            if phase=="step":
                if exclusive & ids:
                    raise ValueError("overlapping model steps")
                exclusive.update(ids)
                agents.update(r["Agent_Id"] for r in rows)
            elif not (groups["step"][0]<=lo<hi<=groups["step"][1] and ids<=groups["step"][3]):
                raise ValueError(f"operation outside training step: {label}")
            groups[phase]=(lo,hi,rows,ids)
        scope=groups["step"][2]
        if route=="fallback":
            native=[r["Kernel_Name"] for r in groups["fallback"][2]]
            if len(native)!=1 or "rmsnorm_fwd" not in native[0] or any("heir_" in r["Kernel_Name"] for r in scope):
                raise ValueError("wrong native fallback dispatch")
            steps.append({"step":i,"dispatches":len(scope),"native_fallback":native[0]})
            continue
        fwd,bwd=(groups[k][2] for k in ("forward","backward"))
        if (groups["forward"][1]>groups["backward"][0]
                or [r["Kernel_Name"] for r in fwd]!=["heir_rms"]
                or sum(r["Kernel_Name"]=="heir_rms" for r in scope)!=1
                or not all("rmsnorm_bwd" in r["Kernel_Name"] for r in bwd)
                or not any("rmsnorm_bwd_finalize" in r["Kernel_Name"] for r in bwd)):
            raise ValueError("wrong forward or native backward dispatch")
        steps.append({"step":i,"dispatches":len(scope),"heir_forward_id":fwd[0]["Dispatch_Id"],
                      "native_backward":[r["Kernel_Name"] for r in bwd]})
    if len(agents)!=1:
        raise ValueError("expected all marked dispatches on one device")

    losses = [abs(x["loss"]-y["loss"]) for r in records[1:] for x,y in zip(reference["steps"],r["steps"],strict=True)]
    grad_ok = all(math.isclose(x["grad_norm"],y["grad_norm"],rel_tol=.001,abs_tol=.01)
                  for r in records[1:] for x,y in zip(reference["steps"],r["steps"],strict=True))
    warmup = 4 if nsteps>=16 else 1
    ref_ms,cand_ms = [median(s["wall_ms"] for s in r["steps"][warmup:]) for r in records[:2]]
    return {"scope":"one paired TP1/BF16 synthetic-data recipe; only the final RMS route is exercised",
            "recipe":recipe,"warmup_steps":warmup,
            "dispatch_attested":True,"loss_max_abs":max(losses),"grad_norm_gate":grad_ok,
            "warm_median_ms":{"reference":ref_ms,"candidate":cand_ms},"warm_time_ratio":cand_ms/ref_ms,
            "limits":{"loss_atol":.001,"grad_norm_atol":.01,"grad_norm_rtol":.001,"max_time_ratio":1.05},
            "pilot_passed":max(losses)<=.001 and grad_ok and cand_ms<=1.05*ref_ms,
            "steps":steps,"production_eligible":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","candidate","profiled_candidate","trace","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    marker,=[f for f in a.trace.rglob("*_marker_api_trace.csv") if "llama-pair-step-1" in f.read_text()]
    pid=marker.name.split("_",1)[0]
    kernel=marker.with_name(pid+"_kernel_trace.csv")
    inputs=(a.reference,a.candidate,a.profiled_candidate)
    with marker.open(newline="") as m,kernel.open(newline="") as k:
        report=compare(*(json.loads(f.read_text()) for f in inputs),list(csv.DictReader(m)),list(csv.DictReader(k)),pid)
    report["evidence_sha256"]={label:sha256(f.read_bytes()).hexdigest() for label,f in
                              zip(("reference","candidate","profiled_candidate","marker_csv","kernel_csv"),
                                  (*inputs,marker,kernel),strict=True)}
    with a.output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
