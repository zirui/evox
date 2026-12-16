"""Bind the gfx950 grouped C4 LDS publication window to bytes and branch joins."""
import argparse
import os
from pathlib import Path
import shutil
from struct import unpack
import subprocess

from isa_drain import PINNED_LEAN, site
from judge import audit_axioms, digest, save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("elf","output","lean"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir()
    lean=a.lean.resolve(strict=True)
    if digest(lean)!=PINNED_LEAN:
        raise RuntimeError("expected pinned Lean")
    snapshot=out/"kernel.hsaco"
    shutil.copyfile(a.elf,snapshot)
    raw=snapshot.read_bytes()
    blocks={}
    for label,offset,n in (("store",0x3d8,13),("read",0x2a0,20)):
        pc,pos=site(raw,"heir_gemm",offset)
        _,end=site(raw,"heir_gemm",offset+4*n-8)
        if end+8!=pos+4*n:
            raise RuntimeError("noncontiguous code slice")
        blocks[label]=pc,list(unpack(f"<{n}I",raw[pos:pos+4*n]))
    (sp,sw),(rp,rw)=(blocks[k] for k in ("store","read"))
    shutil.copyfile(Path(__file__).with_name("GroupedLdsWindow.lean"),out/"GroupedLdsWindow.lean")
    (out/"Bound.lean").write_text(f"""import GroupedLdsWindow
namespace Bound
open GroupedLdsWindow

def storeBytes : List Nat := {sw}
def readBytes : List Nat := {rw}

theorem actualStores : storeBytes = stores := by decide +kernel
theorem actualReads : readBytes = reads := by decide +kernel
theorem execZeroJoin : branchTarget {sp+12} (storeBytes[3]?.getD 0) = {rp} := by decide +kernel
theorem storesJoin : branchTarget {sp+48} (storeBytes[12]?.getD 0) = {rp} := by decide +kernel
end Bound
#print axioms Bound.actualStores
#print axioms Bound.actualReads
#print axioms Bound.execZeroJoin
#print axioms Bound.storesJoin
#print axioms GroupedLdsWindow.published
#print axioms GroupedLdsWindow.ready
#print axioms GroupedLdsWindow.retired
""")
    env={k:v for k,v in os.environ.items() if k not in {"LEAN_SYSROOT","LEAN_SRC_PATH"}}
    env["LEAN_PATH"]=str(out)
    for stem in ("GroupedLdsWindow","Bound"):
        with (out/(stem+".log")).open("w") as log:
            r=subprocess.run([str(lean),"-j1","-M2048","-DwarningAsError=true","-o",stem+".olean",stem+".lean"],
                             cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120,check=False)
        if r.returncode:
            p.exit(21 if stem=="Bound" else 1,f"no LDS certificate; see {stem}.log in {out}\n")
    log=out/"Bound.log"
    # Audit both the concrete word/branch bindings and the scoped theorems.
    text=log.read_text().splitlines()
    for prefix,names in (("Bound",("actualStores","actualReads","execZeroJoin","storesJoin")),
                         ("GroupedLdsWindow",("published","ready","retired"))):
        selected=out/(prefix+"-axioms.log")
        selected.write_text("\n".join(l for l in text if l.startswith("'"+prefix+"."))+"\n")
        audit_axioms(selected,prefix,names)
    if len(text)!=7:
        raise RuntimeError("unexpected extra axiom output")
    save(out/"certificate.json",{"status":"Proved","pc":{"stores":sp,"join_and_reads":rp},
         "scope":"issued LDS stores reach the same drain/barrier/read join on both local branches; publication, operand-readiness and retirement assume their listed execution/participation laws",
         "machine_verified":False,"sha256":{f.name:digest(f) for f in sorted(out.iterdir()) if f.is_file()}})


if __name__=="__main__":
    main()
