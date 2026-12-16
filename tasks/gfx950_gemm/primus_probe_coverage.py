"""Reconcile single-process ROCprof markers with actual Primus probe dispatches."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def reconcile(result, markers, kernels, pid):
    if result.get("numerically_checked") is not True or result.get("eligible") is not False:
        raise ValueError("expected a completed, non-ranking probe")
    cases = []
    seen, windows, agents = set(), [], set()
    for case in result["cases"]:
        if case.get("reference_matches_oracle") is not True:
            raise ValueError("reference did not match the oracle")
        spans = {}
        if set(case["markers"]) != {"reference","candidate"}:
            raise ValueError("expected one reference and one candidate marker")
        for arm, label in case["markers"].items():
            found = [m for m in markers if m["Function"] == label and m["Process_Id"] == pid
                     and m["Domain"] == "MARKER_CORE_RANGE_API"]
            if len(found) != 1 or label in seen:
                raise ValueError(f"missing or duplicate marker: {label}")
            seen.add(label)
            lo, hi = map(int, (found[0]["Start_Timestamp"], found[0]["End_Timestamp"]))
            if not 0 < lo < hi or any(lo < b and a < hi for a,b in windows):
                raise ValueError(f"invalid or overlapping marker: {label}")
            windows.append((lo,hi))
            rows = [k for k in kernels if lo <= int(k["Start_Timestamp"]) < int(k["End_Timestamp"]) <= hi]
            agents.update(k["Agent_Id"] for k in rows)
            if not rows or len({k["Dispatch_Id"] for k in rows}) != len(rows) or len(agents) != 1:
                raise ValueError(f"missing or ambiguous dispatches: {label}")
            spans[arm] = {"marker":label,"symbols":[k["Kernel_Name"] for k in rows],
                          "device_ns":sum(int(k["End_Timestamp"])-int(k["Start_Timestamp"]) for k in rows)}
        ref, cand = (spans[k]["symbols"] for k in ("reference","candidate"))
        kind, route = case["kind"], case.get("route","heir")
        ref_prefix = {"rms":"rmsnorm_fwd_kernel", "gqa":"gluon_attn_fwd", "grouped_backward":"_grouped_variable_k_gemm_kernel"}[kind]
        if any(n.startswith("heir_") for n in ref) or sum(n.startswith(ref_prefix) for n in ref) != 1:
            raise ValueError("unexpected native reference dispatch")
        if kind == "grouped_backward" and sum(n.startswith("_grouped_bf16_persistent_gemm_kernel") for n in ref) != 1:
            raise ValueError("missing native dgrad")
        if route == "fallback":
            if cand != ref:
                raise ValueError("fallback did not dispatch the native route")
        elif route == "heir":
            symbol = "heir_gemm" if kind == "grouped_backward" else f"heir_{kind}"
            observed = [n for n in cand if n.startswith("heir_")]
            if observed != [symbol]*case.get("heir_dispatches",1) or any(n.startswith(ref_prefix) for n in cand):
                raise ValueError("missing or unexpected HEIR dispatch")
        else:
            raise ValueError(f"unknown route {route}")
        cases.append({"kind":kind,"route":route,"spans":spans})
    if not cases:
        raise ValueError("empty workload")
    total = sum(c["spans"]["reference"]["device_ns"] for c in cases)
    selected = sum(c["spans"]["reference"]["device_ns"] for c in cases if c["route"] == "heir")
    return {"scope":"marked operator probes only, not model coverage", "cases":cases,
            "calls":{"heir":sum(c["route"]=="heir" for c in cases),"fallback":sum(c["route"]=="fallback" for c in cases)},
            "reference_device_ns":{"total":total,"heir_cases":selected,"fallback_cases":total-selected},
            "model_coverage":None,"model_throughput":None,"eligible":False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path)
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    marker, = a.trace.rglob("*_marker_api_trace.csv")
    pid = marker.name.split("_",1)[0]
    kernel = marker.with_name(pid+"_kernel_trace.csv")
    with marker.open(newline="") as m, kernel.open(newline="") as k:
        report = reconcile(json.loads(a.result.read_text()),list(csv.DictReader(m)),list(csv.DictReader(k)),pid)
    report["evidence_sha256"] = {f.name:sha256(f.read_bytes()).hexdigest() for f in (a.result,marker,kernel)}
    with a.output.open("x") as out:
        json.dump(report,out,indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
