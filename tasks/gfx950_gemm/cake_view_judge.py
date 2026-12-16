"""Fixed-budget, compile-only A/B gate for the shared BF16 view contract."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def replay(compiler, corpus):
    sys.path.insert(0,str(compiler))
    import heir
    import row_ir

    seeds = {c["id"]: c for c in corpus["cases"]}
    cases = [*seeds.values()]
    for mutation in corpus["mutations"]:
        cases.append({**seeds[mutation["base"]], **mutation, "passes":False})
    cases_out = []
    for case in cases:
        record = {k:case[k] for k in ("id","family","split","anchor","passes")}
        shape, waves = case["shape"], case["waves"]
        try:
            if case["family"] in ("dense","grouped"):
                m,n,k = shape
                columns = case["columns"]
                rows = 16*waves
                plan = heir.read_plan(HERE/"reference_plan.json")
                plan.update(block=[64*waves,1,1],grid=[n//(16*columns),m//rows,1],column_tiles=columns)
                plan["loop"]["iterations"] = k//32
                plan["lds"] = {"A":{"base":0,"bytes":1024*waves},"B":{"base":1024*waves,"bytes":1024*columns}}
                for op in plan["loop"]["body"]:
                    if op["id"] in ("ga","sa"):
                        op["waves"] = list(range(waves))
                buffers, views = None, None
                if case["family"]=="grouped":
                    packed = 0
                    views = []
                    for expert,length in enumerate(case["lengths"]):
                        for _ in range((length+rows-1)//rows):
                            views.append((packed,expert*n))
                            packed += rows
                    if packed!=m:
                        raise RuntimeError("frozen extent differs from the workload's padded rows")
                    if "weight_row" in case:
                        views[0] = (views[0][0],case["weight_row"])
                    buffers = {"A":{"shape":[m,k],"access":"read"},"W":{"shape":[n*len(case["lengths"]),k],"access":"read"},
                               "C":{"shape":[m,n],"access":"write"}}
                    record["tile_count"] = len(views)
                code = heir.emit(plan,shape,buffers,tile_views=views)
                record["binding"] = {"grid":plan["grid"],"block":plan["block"]}
            elif case["family"] in ("mla","mla_commit","mla_handoff"):
                reader = {"operations":["paged_prefix","dot_sum","online_max_sum"],"waves":waves,"width":576}
                page_args = (shape,case["offsets"],case["indices"],case["last"])
                if case["family"]=="mla":
                    if not hasattr(row_ir,"bind_paged_mla"):
                        raise ValueError("unsupported_ir: op=paged_prefix")
                    record["binding"] = row_ir.bind_paged_mla(reader,*page_args)
                    code = row_ir.emit_row(reader)
                else:
                    if not hasattr(row_ir,"bind_paged_commit"):
                        raise ValueError("unsupported_ir: op=prefix_commit")
                    plan = {**reader,"operations":["prefix_commit"]}
                    record["binding"] = row_ir.bind_paged_commit(plan,*page_args,case["before"],case["commit"],case["loc"])
                    if case["family"]=="mla_handoff":
                        if not hasattr(row_ir,"check_kv_handoff"):
                            raise ValueError("unsupported_ir: op=kv_handoff")
                        record["binding"]["handoff"] = row_ir.check_kv_handoff(case["handoff"])
                    code = row_ir.emit_row(plan)
                    record["decode_source_sha256"] = sha256(row_ir.emit_row(reader).encode()).hexdigest()
            else:
                if case["family"]=="gqa":
                    ops = ["causal_prefix","mfma_tile16x32","online_max_sum","bf16_probability"]
                elif case["family"]=="rms":
                    ops = ["vec8","square_sum","rms_scale"]
                    if case.get("saved"):
                        ops.append("save_inv_rms")
                else:
                    raise RuntimeError("unknown corpus family")
                plan = {"operations":ops,"waves":waves,"width":case["width"]}
                if hasattr(row_ir,"bind_row"):
                    record["binding"] = row_ir.bind_row(plan,shape)
                code = row_ir.emit_row(plan)
            record.update(accepted=True,source_sha256=sha256(code.encode()).hexdigest())
        except ValueError as exc:
            record.update(accepted=False,diagnostic=str(exc))
        cases_out.append(record)
    return cases_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--candidate",type=Path,default=HERE)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--corpus",type=Path,default=HERE/"cake_view_corpus.json")
    parser.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    corpus_path = args.corpus.resolve()
    raw = corpus_path.read_bytes()
    corpus = json.loads(raw)
    if args.worker:
        print(json.dumps(replay(args.worker.resolve(),corpus)))
        return
    if not args.baseline or not args.output:
        parser.error("--baseline and --output are required")
    hashes = {a:{f:sha256((d/f).read_bytes()).hexdigest() for f in corpus["baseline"]}
              for a,d in (("baseline",args.baseline),("candidate",args.candidate))}
    if hashes["baseline"]!=corpus["baseline"]:
        raise ValueError("baseline is not the frozen pre-revision compiler")
    results = {}
    for arm,d in (("baseline",args.baseline),("candidate",args.candidate)):
        results[arm] = json.loads(subprocess.check_output(
            [sys.executable,__file__,"--worker",str(d.resolve()),"--corpus",str(corpus_path)],timeout=90,text=True))
    data = {c["id"]:c for c in (*corpus["cases"],*corpus["mutations"])}
    problems, improved, admitted = [], [], []
    for old,new in zip(results["baseline"],results["candidate"],strict=True):
        cid = old["id"]
        if cid!=new["id"]:
            raise RuntimeError("compiler arms replayed different cases")
        expected = data[cid]
        if old["passes"]:
            if expected.get("previously_expressible",True):
                if not all(r["accepted"] and r.get("source_sha256")==expected["source_sha256"] for r in (old,new)):
                    problems.append(f"{cid}: valid case differs from the archived emitted HIP")
            elif (old["accepted"] or not new["accepted"]
                  or old.get("diagnostic")!=expected.get("unsupported_diagnostic","unsupported_ir: op=paged_prefix")):
                problems.append(f"{cid}: expected unsupported baseline and admitted candidate")
            else:
                admitted.append(cid)
            if any(new.get("binding",{}).get(k)!=v for k,v in expected["launch"].items()):
                problems.append(f"{cid}: checked launch differs from the archived launch")
        elif new["accepted"] or not new.get("diagnostic","").startswith(expected["diagnostic"]):
            problems.append(f"{cid}: missing localized rejection")
        elif old["accepted"]:
            improved.append(cid)
    report = {"scope":corpus["scope"],"corpus_sha256":sha256(raw).hexdigest(),"compiler_sha256":hashes,
              "attempts_per_arm":len(data),"results":results,"new_rejections":improved,"new_admissions":admitted,
              "problems":problems,"passed":not problems and bool(improved or admitted),
              "production_eligible":False,"machine_verified":False}
    with args.output.open("x") as output:
        json.dump(report,output,indent=2)
        output.write("\n")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
