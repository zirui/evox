"""Run the same finite ISA edit budget and negative gate on development/holdout sites."""
import argparse
from hashlib import sha256
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

from isa_drain import approved_isa
from judge import digest, missing_isa_features, save
from heir import emit, read_plan


HERE=Path(__file__).resolve().parent


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("copy","grouped","output","lean"):
        cli.add_argument(field,type=Path)
    args=cli.parse_args()
    out=args.output.resolve()
    out.mkdir()
    corpus_path=HERE/"cake_isa_corpus.json"
    corpus=json.loads(corpus_path.read_text())
    if len(corpus["candidates"])!=corpus["budget_per_site"]:
        raise RuntimeError("candidate budget differs from the frozen corpus")
    report={}
    for family,site in corpus["sites"].items():
        parent=getattr(args,family)/"kernel.hsaco"
        if digest(parent)!=site["parent_sha256"]:
            raise RuntimeError(f"unknown parent {family}")
        root=out/family
        root.mkdir()
        trials=[]
        for case in (*corpus["candidates"],*corpus["negative_controls"]):
            path=root/(case["id"]+".s")
            path.write_text("\n".join(case["assembly"])+"\n")
            trial=root/case["id"]
            argv=[sys.executable,str(HERE/"isa_drain.py"),str(parent),str(path),str(trial),
                  "--parent-sha256",site["parent_sha256"],"--entry",site["entry"],
                  "--offset",str(site["offset"]),"--lean",str(args.lean)]
            completed=subprocess.run(argv,capture_output=True,text=True,timeout=300,check=False)
            (root/(case["id"]+".log")).write_text(completed.stdout+completed.stderr)
            certificate=trial/"certificate.json"
            verdict={"id":case["id"],"exit":completed.returncode,"certificate":certificate.is_file()}
            if case["accepted"]:
                if completed.returncode:
                    raise RuntimeError(f"expected an admitted edit: {family}/{case['id']}")
                binary,proof=approved_isa(parent,trial,site)
                identical=digest(binary)==digest(parent)
                if identical!=case["byte_identical"]:
                    raise RuntimeError("round trip changed bytes, or intended edit was absent")
                verdict.update(binary_sha256=digest(binary),certificate_sha256=proof,byte_identical=identical)
            elif completed.returncode not in (20,21) or certificate.exists():
                raise RuntimeError(f"negative control escaped or failed opaquely: {family}/{case['id']}")
            if case["id"]=="wrong-counter":
                # Compare the legacy gate on the real assembled but forbidden ELF.
                listing=subprocess.check_output(["llvm-objdump","-d","--mcpu=gfx950",str(trial/"kernel.hsaco")],
                                                timeout=30,text=True)
                (trial/"isa.txt").write_text(listing)
                symbol=listing.split("<heir_gemm>:",1)[1].split("<heir_mfma>:",1)[0]
                missing=missing_isa_features(read_plan(parent.with_name("plan.json")) if family=="copy" else
                                             json.loads(parent.with_name("binding.json").read_text())["plan"],symbol)
                if missing:
                    raise RuntimeError("negative does not discriminate the legacy presence check")
                verdict["legacy_presence_accepted"]=True
            trials.append(verdict)
        altered=root/"wrong-site-certificate"
        shutil.copytree(root/"coalesce",altered)
        certificate=altered/"certificate.json"
        misplaced=json.loads(certificate.read_text())
        misplaced["offset"]+=4
        save(certificate,misplaced)
        try:
            approved_isa(parent,altered,site)
        except ValueError as exc:
            if "frozen edit site" not in str(exc):
                raise
        else:
            raise RuntimeError("a certificate may not select a different edit site")
        if family=="copy":
            plan=read_plan(parent.with_name("plan.json"))
            shape=tuple(site["logical_shapes"][0])
            buffers={b:{"shape":list(shape),"access":a} for b,a in (("X","read"),("Y","write"))}
            views=None
        else:
            binding=json.loads(parent.with_name("binding.json").read_text())
            plan,views=(binding[k] for k in ("plan","views"))
            buffers={b:binding["buffers"][b] for b in ("A","W","C")}
            m,k=buffers["A"]["shape"]
            shape=(m,buffers["C"]["shape"][1],k)
        heir_trials=[]
        for edit in ("unchanged","remove-vmem-drain"):
            proposed=copy.deepcopy(plan)
            if edit=="remove-vmem-drain":
                proposed["loop"]["body"]=[op for op in plan["loop"]["body"]
                                           if not (op["op"]=="wait" and op.get("counter")=="vmem")]
            try:
                source=emit(proposed,shape,buffers,tile_views=views)
            except ValueError as exc:
                if edit=="unchanged" or "completion_not_established" not in str(exc):
                    raise
                heir_trials.append({"id":edit,"accepted":False,"diagnostic":str(exc)})
            else:
                checksum=sha256(source.encode()).hexdigest()
                if edit!="unchanged" or checksum!=digest(parent.with_name("kernel.hip.cpp")):
                    raise RuntimeError("unexpected HEIR expressibility result")
                heir_trials.append({"id":edit,"accepted":True,"source_sha256":checksum})
        report[family]={"split":site["split"],"parent_sha256":site["parent_sha256"],"trials":trials,
                        "heir_trials":heir_trials,"wrong_site_certificate_rejected":True}
    save(out/"result.json",{"corpus_sha256":digest(corpus_path),"sites":report,"machine_verified":False,
                            "passed":True,"scope":"compile and scoped proof only; no negative dispatch"})


if __name__=="__main__":
    main()
