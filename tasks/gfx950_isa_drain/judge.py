"""Task-local assembly, proof and measured replay for the ISA campaign."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys


HERE=Path(__file__).resolve().parent
TOOLS=HERE.parent/"gfx950_gemm"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    required=("HEIR_ISA_PARENT","HEIR_ISA_LEAN","HEIR_ISA_PCI")
    parent,lean,pci=(os.getenv(k) for k in required)
    result={"status":"resource_wait","eligible":False,"score":None,"checks":[],"profile":{"status":"skipped"},
            "summary":"set the pinned parent, Lean and isolated MI355X PCI"}
    if parent and lean and pci:
        corpus_file=TOOLS/"cake_isa_corpus.json"
        corpus=json.loads(corpus_file.read_text())["sites"]["copy"]
        immutable=(Path(__file__),corpus_file,*(TOOLS/f for f in ("isa_drain.py","DrainPair.lean","cake_isa_copy_judge.py",
                                                                  "heir.py","primus_row_judge.py","judge.py","row_ir.py")))
        identity={"pci":pci,"parent":corpus["parent_sha256"],"tools":[sha256(f.read_bytes()).hexdigest() for f in immutable]}
        if root:=os.getenv("EVOX_RUN_ROOT"):
            baseline=Path(root)/"trials/0000/result.json"
            if a.output.parent.name!="0000" and (not baseline.exists() or
                    json.loads(baseline.read_text()).get("metrics",{}).get("identity")!=identity):
                result.update(status="error",summary="compiler, parent or device changed since baseline")
                a.output.write_text(json.dumps(result,indent=2)+"\n")
                return
        out=a.output.with_name("isa-evidence")
        out.mkdir()
        proof=out/"proof"
        src=a.candidate/"tasks/gfx950_isa_drain/drain.s"
        assembled=subprocess.run([sys.executable,str(TOOLS/"isa_drain.py"),str(Path(parent)/"kernel.hsaco"),str(src),str(proof),
                                  "--parent-sha256",corpus["parent_sha256"],"--entry",corpus["entry"],
                                  "--offset",str(corpus["offset"]),"--lean",lean],
                                 capture_output=True,text=True,timeout=120,check=False)
        log=out/"assembly.log"
        log.write_text(assembled.stdout+assembled.stderr)
        result.update(status="invalid" if assembled.returncode in (20,21) else "error",
                      summary=(assembled.stderr.strip() or "ISA certification failed"),artifacts=[str(log)])
        if not assembled.returncode:
            checked=out/"device"
            replay=subprocess.run([sys.executable,str(TOOLS/"cake_isa_copy_judge.py"),parent,str(proof),str(checked),"--pci",pci],
                                  capture_output=True,text=True,timeout=120,check=False)
            runlog=out/"device.log"
            runlog.write_text(replay.stdout+replay.stderr)
            result["artifacts"].extend(str(f) for f in (proof/"certificate.json",runlog))
            if replay.returncode:
                result.update(status="error",summary="dispatch, bitwise oracle or trace did not pass")
            else:
                artifact=checked/"result.json"
                evidence=json.loads(artifact.read_text())
                ratios=[r["median_us"]["isa"]/r["median_us"]["heir"] for r in evidence["cases"]]
                allowed=len(ratios)==2 and all(math.isfinite(x) and 0<x<=1.05 for x in ratios)
                worst=max(ratios,default=math.inf)
                score=1.0/worst if allowed and worst<.95 else 1.0
                result.update(status="ok",eligible=allowed,score=score if allowed else None,
                              checks=[{"name":"two_entry_lean_and_bitwise_replay","passed":True},
                                      {"name":"both_launches_nonregression","passed":allowed}],
                              summary="certified ISA copy replay passed" if allowed else "latency gate did not pass",
                              metrics={"latency_ratios":ratios,"machine_verified":False,"identity":identity},
                              profile={"status":"ok","artifacts":[str(artifact)],"summary":"same-oracle development and held-out traces"})
                result["artifacts"].append(str(artifact))
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
