"""Development/experimental judge. Run only inside the allocated gfx950 container."""
from __future__ import annotations

import argparse
import ast
import ctypes
from fractions import Fraction
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback

from heir import CONTRACT, CONTRACTS, check, emit, expression, read_plan, render

HERE = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def command(argv, path, timeout=180, cwd=None):
    with path.open("w") as log:
        completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False, cwd=cwd)
    if completed.returncode:
        raise RuntimeError(f"command failed ({completed.returncode}): {argv}; see {path}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_baseline(out, name, actual):
    root = os.environ.get("EVOX_RUN_ROOT")
    if not root:
        return
    trials = Path(root).resolve()/"trials"
    baseline = trials/"0000"
    if out.resolve().parent.parent != trials:
        raise RuntimeError("campaign_identity: output is outside this run's trials")
    result_path = baseline/"result.json"
    if not result_path.exists() and out.resolve().parent == baseline:
        return  # Only the initial baseline may establish the frozen identity.
    try:
        result = read_plan(result_path)
        if not isinstance(result, dict) or result.get("status") != "ok" or result.get("eligible") is not True or not isinstance(result.get("artifacts"), list):
            raise RuntimeError("campaign_identity: baseline is not eligible")
        paths = {}
        for filename in (name, "evidence-sha256.json"):
            matches = [Path(p) for p in result["artifacts"] if Path(p).name == filename]
            if len(matches) != 1 or not matches[0].resolve().is_relative_to(baseline):
                raise RuntimeError("campaign_identity: missing, ambiguous or external baseline artifact")
            paths[filename] = matches[0]
        hashes = read_plan(paths["evidence-sha256.json"])
        if hashes.get(str(paths[name])) != digest(paths[name]):
            raise RuntimeError("campaign_identity: baseline artifact checksum mismatch")
        record = read_plan(paths[name])
        changed = [key for key, value in actual.items() if key not in record or json.dumps(record[key], sort_keys=True) != json.dumps(value, sort_keys=True)]
        if changed:
            raise RuntimeError(f"campaign_identity: {name} changed: {', '.join(changed)}")
        if isinstance(record.get("source_sha256"), dict):
            for path, expected in record["source_sha256"].items():
                if digest(Path(path)) != expected:
                    raise RuntimeError(f"campaign_identity: dependency changed: {path}")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError(f"campaign_identity: invalid baseline record {name}: {exc}") from exc


def audit_axioms(path, namespace, names):
    rows = re.findall(r"'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", path.read_text())
    expected = {namespace + "." + name for name in names}
    if len(names) != len(set(names)) or len(rows) != len(names) or {name for name, _ in rows} != expected:
        raise RuntimeError("incomplete or duplicate Lean axiom audit")
    audit = {}
    for name, axioms in rows:
        used = {a.strip() for a in axioms.split(",") if a.strip()}
        if not used <= {"propext", "Quot.sound"}:
            raise RuntimeError(f"unapproved Lean axioms: {name}: {used}")
        audit[name] = sorted(used)
    return audit


def ordered_kernels(events):
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    for event in kernels:
        valid_name = isinstance(event.get("name"), str) and bool(event["name"])
        valid_times = all(type(event.get(key)) in (int, float) and math.isfinite(event[key]) for key in ("ts", "dur"))
        if not valid_name or not valid_times or event["dur"] <= 0:
            raise RuntimeError("invalid GPU kernel event")
    # Chrome trace arrays are not guaranteed to be serialized in execution order.
    return sorted(kernels, key=lambda event: event["ts"])


def validate_inputs(torch, a, w, c, shape):
    M, N, K = shape
    for tensor, expected in ((a, (M, K)), (w, (N, K)), (c, (M, N))):
        if tuple(tensor.shape) != expected or tensor.dtype != torch.bfloat16 or not tensor.is_cuda:
            raise ValueError("runtime_contract: shape/dtype/device")
        if not tensor.is_contiguous():
            raise ValueError("runtime_contract: strides")
        if tensor.device != a.device or tensor.data_ptr() % 16:
            raise ValueError("runtime_contract: device/alignment")
        storage = tensor.untyped_storage()
        if tensor.data_ptr() + tensor.numel()*2 > storage.data_ptr() + storage.nbytes():
            raise ValueError("runtime_contract: allocation interval")
    if len({x.untyped_storage().data_ptr() for x in (a, w, c)}) != 3:
        raise ValueError("runtime_contract: distinct allocations required")
    intervals = [(x.data_ptr(), x.data_ptr() + x.numel()*2) for x in (a, w, c)]
    for i in range(3):
        for j in range(i):
            if max(intervals[i][0], intervals[j][0]) < min(intervals[i][1], intervals[j][1]):
                raise ValueError("runtime_contract: alias")
    for tensor in (a, w):
        bits = tensor.view(torch.int16).to(torch.int32) & 0xffff
        exponent = bits & 0x7f80
        allowed = (bits == 0) | ((exponent >= 0x80) & (exponent < 0x7f80) & ((bits & 0x7fff) <= 0x3f80))
        if not bool(allowed.all()):
            raise ValueError("runtime_contract: input value domain")


def make_inputs(torch, shape, case):
    M, N, K = shape
    if case == "binary":
        a = (torch.randint(-8,9,(M,K),device="cuda").float()/8).bfloat16()
        w = (torch.randint(-8,9,(N,K),device="cuda").float()/8).bfloat16()
        return a, w
    if case.startswith("random_"):
        torch.manual_seed(int(case.removeprefix("random_")))
        a = torch.randn((M,K), device="cuda")
        w = torch.randn((N,K), device="cuda")
        return (a/a.abs().max()).bfloat16(), (w/w.abs().max()).bfloat16()
    a = torch.zeros((M,K), dtype=torch.bfloat16, device="cuda")
    w = torch.zeros((N,K), dtype=torch.bfloat16, device="cuda")
    if case == "one":
        a.fill_(1)
        w.fill_(1)
    elif case.startswith("k"):
        k = int(case[1:])
        a[:,k] = (torch.arange(M,device="cuda") % 16 + 1).float()/16
        w[:,k] = (torch.arange(N,device="cuda") % 13 + 1).float()/16
    elif case.startswith("cancel"):
        shift, exponent = map(int, case.removeprefix("cancel").split("_e"))
        width = K//4 + shift
        a.fill_(1)
        w.fill_(2.0**-exponent)
        w[:, :width] = 1
        w[:, -width:] = -1
    elif case != "zero":
        raise RuntimeError(f"unknown input recipe: {case}")
    return a, w


def evaluate(candidate, out):
    out.mkdir(parents=True, exist_ok=False)
    checks = []
    phase_start = time.perf_counter()
    phase_seconds = {}
    proof_record = None
    sync_record = None
    result = {
        "status": "error", "eligible": False, "score": None, "metrics": {},
        "checks": checks, "artifacts": [], "profile": {"status": "skipped"},
        "summary": "not completed",
    }
    try:
        plan_path = candidate / "tasks/gfx950_gemm/bf16_nt_seed.json"
        snapshot = out / "plan.json"
        snapshot.write_bytes(plan_path.read_bytes())
        trusted = {name: digest(HERE/name) for name in ("heir.py", "judge.py", "test_heir.py", "task.md", "run.sh", "task.toml", "reference_plan.json", "Layout.lean", "Schedule.lean")}
        plan = read_plan(snapshot)
        identity = {
            "contract": os.environ.get("HEIR_CONTRACT", CONTRACT), "trusted_source_sha256": trusted,
            "image_id": os.environ.get("HEIR_IMAGE_ID"), "node": os.environ.get("HEIR_NODE"),
            "visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
            "integration_pythonpath": os.environ.get("PYTHONPATH"),
            "megatron_revision": os.environ.get("HEIR_MEGATRON_REV"),
        }
        save(out / "environment.json", {**identity, "campaign_root": os.environ.get("EVOX_RUN_ROOT") or None})
        check_baseline(out, "environment.json", identity)
        check_baseline(out, "primus-integration.json", {"megatron_revision": identity["megatron_revision"]})
        save(out / "static.json", check(plan))
        if plan["contract"] != identity["contract"]:
            raise ValueError("runtime_contract: candidate cannot choose the evaluation workload")
        shape, kernel_shape = CONTRACTS[plan["contract"]]
        # The IR proof phase describes the aligned kernel, not the logical adapter.
        M, N, K = kernel_shape
        checks.append({"name": "fixed_plan_static_checks", "passed": True})
        command([sys.executable, "-m", "unittest", "-v", "test_heir"], out / "unit-tests.log")
        checks.append({"name": "checker_positive_negative_tests", "passed": True})

        phase_seconds["static_checks"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        proof_dir = out / "proof"
        proof_dir.mkdir()
        lean_root = Path(os.environ["HEIR_LEAN_ROOT"])
        lean = lean_root / "bin/lean"
        lean_hash = digest(lean)
        check_baseline(out, "layout-proof.json", {"lean_root": str(lean_root), "lean_binary_sha256": lean_hash})
        if lean_hash != "8fadc3ed92cc9decb94c96ee9c0876e91e03a3a5e69138f32114f02789e2766c":
            raise RuntimeError("unapproved Lean binary")
        lean_command = ["env", "-u", "LEAN_SRC_PATH", "-u", "LEAN_SYSROOT", f"LEAN_PATH={proof_dir}", str(lean)]
        command(lean_command + ["--version"], proof_dir / "version.log", cwd=proof_dir)
        if "version 4.24.0," not in (proof_dir / "version.log").read_text():
            raise RuntimeError("unapproved Lean version")
        proof_record = {
            "status": "Unknown", "scope": "Nat IR layout arithmetic, not FP, ISA, concurrency or pointer-base validity",
            "plan_sha256": digest(snapshot), "model_sha256": digest(HERE/"Layout.lean"),
            "kernel_shape": list(kernel_shape), "logical_shape": list(shape), "adapter_semantics_proved": False,
            "lean_binary_sha256": lean_hash, "lean_root": str(lean_root),
            "toolchain_trust": "operator-provided read-only extraction of pinned official Lean archive; OS and imported standard library trusted",
            "composition": "32-element K steps; contiguous K partitions and ordered FP32 partial addition; only index coverage, not FP associativity, is proved; 2-byte elements, 16-byte loads, 2-byte C stores, B/output columns +16*c, B LDS +1024*c, B producers wave0",
        }
        save(out / "layout-proof.json", proof_record)
        nodes = {name: expression(text) for name, text in plan["maps"].items()}
        if any(isinstance(node, ast.Sub) for tree in nodes.values() for node in ast.walk(tree)) or plan["lds"]["A"]["base"] + 2048 > plan["lds"]["B"]["base"]:
            proof_record.update(status="Unsupported", reason="Nat bridge excludes subtraction and reversed slot order")
            save(out / "layout-proof.json", proof_record)
            raise ValueError("required IR proof subset not supported")
        theory = (HERE/"Layout.lean").read_text()
        (proof_dir / "Layout.lean").write_text(theory)
        command(lean_command + ["-o", "Layout.olean", "Layout.lean"], proof_dir / "layout.log", timeout=120, cwd=proof_dir)
        rhs = {
            "a_row": "t/4", "a_k": "8*(t%4)", "b_row": "(t%64)/4", "b_k": "8*((t%64)%4)",
            "a_copy": "Layout.aCopy t", "b_copy": "Layout.bCopy (t%64)",
            "a_read": "Layout.aRead (t/64) (t%64)", "b_read": "Layout.bRead 0 (t%64)",
            "c_row": "Layout.row (t/64) (t%64) j", "c_col": "Layout.col (t%64) 0",
        }
        bound = ["import Layout", "namespace BoundIR"]
        bound_names = []
        definitions = "Layout.row, Layout.col, Layout.aCopy, Layout.bCopy, Layout.aRead, Layout.bRead"
        for name, node in nodes.items():
            # The restricted nonnegative grammar shares C/Lean operators; remove only C literal suffixes.
            term = re.sub(r"\b(\d+)u\b", r"\1", render(node))
            bound.append(f"def {name} (t j : Nat) : Nat :=\n  let w := t/64\n  let l := t%64\n  {term}")
            bound.append(f"theorem {name}_binding (t j : Nat) : {name} t j = {rhs[name]} := by\n  simp [{name}, {definitions}]")
            bound_names.append(name + "_binding")
        columns = plan["column_tiles"]
        parts = plan["loop"]["partitions"]
        abase, bbase = plan["lds"]["A"]["base"], plan["lds"]["B"]["base"]
        facts = {
            "shape_binding": f"Layout.staticShape {M} {N} {K}",
            "columns_binding": f"{columns} = 1 ∨ {columns} = 2 ∨ {columns} = 4",
            "partition_binding": f"({parts}=1 ∨ {parts}=2 ∨ {parts}=4) ∧ {K//32}%{parts}=0",
            "slots_binding": f"{abase}+2048 ≤ {bbase} ∧ {abase}%16=0 ∧ {bbase}%16=0 ∧ {bbase}+1024*{columns} ≤ 8192 ∧ {plan['lds']['A']['bytes']}=2048 ∧ {plan['lds']['B']['bytes']}=1024*{columns}",
            "launch_binding": f"{plan['grid'][0]}={N}/(16*{columns}) ∧ {plan['grid'][1]}={M}/32 ∧ {plan['grid'][2]}=1 ∧ {plan['loop']['iterations']}={K}/32 ∧ {plan['block'][0]}=128 ∧ {plan['block'][1]}=1 ∧ {plan['block'][2]}=1 ∧ {plan['wave_size']}=64",
        }
        for name, proposition in facts.items():
            tactic = "unfold Layout.staticShape; decide" if name == "shape_binding" else "decide"
            bound.append(f"theorem {name} : {proposition} := by {tactic}")
            bound_names.append(name)
        substitutions = ", ".join(name + "_binding" for name in nodes)
        aa = f"2*((32*by_ + a_row t 0)*{K} + 32*q + a_k t 0)"
        ww = f"2*((16*{columns}*bx + 16*c + b_row t 0)*{K} + 32*q + b_k t 0)"
        cc = f"2*((32*by_ + c_row t j)*{N} + 16*{columns}*bx + 16*c + c_col t j)"
        bound.append(f'''theorem accesses (bx by_ q t c j : Nat)
    (hbx : bx < {N}/(16*{columns})) (hby : by_ < {M}/32) (hq : q < {K}/32)
    (ht : t < 128) (hc : c < {columns}) (hj : j < 4) :
    {aa}+16 ≤ 2*{M}*{K} ∧ ({aa})%16=0 ∧
    {ww}+16 ≤ 2*{N}*{K} ∧ ({ww})%16=0 ∧
    {cc}+2 ≤ 2*{M}*{N} ∧ ({cc})%2=0 ∧
    2*{M}*{K}<2^32 ∧ 2*{N}*{K}<2^32 ∧ 2*{M}*{N}<2^32 := by
  have h := Layout.static_global_vectors {M} {N} {K} {columns} bx by_ q t (t%64) (t/64) c j
    shape_binding columns_binding hbx hby hq ht (by omega) (by omega) hc hj
  simpa [{substitutions}, Layout.aGlobal, Layout.wGlobal, Layout.cStore, Layout.row, Layout.col, Nat.add_assoc] using h

theorem local_owners (t c j : Nat) (ht : t < 128) (hc : c < {columns}) (hj : j < 4) :
    c_row t j < 32 ∧ 16*c + c_col t j < 16*{columns} := by
  have h := Layout.local_bounds (t/64) (t%64) j c {columns} (by omega) (by omega) hj hc
  simpa [c_row_binding, c_col_binding, Layout.col] using h''')
        bound_names += ["accesses", "local_owners"]
        bound.append(f'''theorem k_partition_index (p q : Nat) (hp : p < {parts}) (hq : q < {K//32}/{parts}) :
    p*({K//32}/{parts})+q < {K//32} ∧ (p*({K//32}/{parts})+q)/({K//32}/{parts})=p ∧
    (p*({K//32}/{parts})+q)%({K//32}/{parts})=q := by
  exact Layout.partition_index {K//32} {parts} p q (by decide) partition_binding.1 hp hq

theorem k_partition_coverage (q : Nat) (hq : q < {K//32}) :
    q/({K//32}/{parts}) < {parts} ∧ q%({K//32}/{parts}) < {K//32}/{parts} ∧
    (q/({K//32}/{parts}))*({K//32}/{parts})+q%({K//32}/{parts})=q := by
  exact Layout.partition_coverage {K//32} {parts} q (by decide) partition_binding.1 hq''')
        bound_names += ["k_partition_index", "k_partition_coverage"]
        bound.append(f'''theorem global_output_owners (bx by_ t c j bx' by' t' c' j' : Nat)
    (hbx : bx < {N}/(16*{columns})) (hby : by_ < {M}/32)
    (ht : t < 128) (hc : c < {columns}) (hj : j < 4)
    (hbx' : bx' < {N}/(16*{columns})) (hby' : by' < {M}/32)
    (ht' : t' < 128) (hc' : c' < {columns}) (hj' : j' < 4)
    (heq : 2*((32*by_ + c_row t j)*{N} + 16*{columns}*bx + 16*c + c_col t j) =
      2*((32*by' + c_row t' j')*{N} + 16*{columns}*bx' + 16*c' + c_col t' j')) :
    bx = bx' ∧ by_ = by' ∧ t = t' ∧ c = c' ∧ j = j' := by
  apply Layout.global_output_injective {M} {N} {K} {columns} bx by_ t c j bx' by' t' c' j'
    shape_binding columns_binding hbx hby ht hc hj hbx' hby' ht' hc' hj'
  simpa [c_row_binding, c_col_binding, Layout.cStore, Layout.col, Nat.add_assoc] using heq

theorem global_output_complete (m n : Nat) (hm : m < {M}) (hn : n < {N}) :
    ∃ bx by_ t c j : Nat,
      bx < {N}/(16*{columns}) ∧ by_ < {M}/32 ∧ t < 128 ∧ c < {columns} ∧ j < 4 ∧
      2*((32*by_ + c_row t j)*{N} + 16*{columns}*bx + 16*c + c_col t j) = 2*(m*{N}+n) := by
  have h := Layout.global_output_coverage {M} {N} {K} {columns} m n
    shape_binding columns_binding hm hn
  simpa [c_row_binding, c_col_binding, Layout.cStore, Layout.col, Nat.add_assoc] using h''')
        bound_names += ["global_output_owners", "global_output_complete"]
        bound += ["#print axioms " + name for name in bound_names] + ["end BoundIR"]
        (proof_dir / "Bound.lean").write_text("\n\n".join(bound) + "\n")
        try:
            command(lean_command + ["-o", "Bound.olean", "Bound.lean"], proof_dir / "bound.log", timeout=120, cwd=proof_dir)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            proof_record.update(status="Timeout" if isinstance(exc, subprocess.TimeoutExpired) else "Unknown", reason="actual plan binding proof not established")
            save(out / "layout-proof.json", proof_record)
            raise ValueError("required IR binding proof not established") from exc
        model_names = re.findall(r"(?m)^#print axioms (\w+)$", theory)
        if len(model_names) != 20:
            raise RuntimeError("unexpected layout theorem set")
        axiom_audit = audit_axioms(proof_dir/"layout.log", "Layout", model_names)
        axiom_audit.update(audit_axioms(proof_dir/"bound.log", "BoundIR", bound_names))
        mutants = {
            "row": ("16*w + 4*(l/16) + j", "16*w + 4*(l/16)", "Layout.row 0 0 1 ≠ 1"),
            "B": ("1024*c + 2*((l%16)*32 + 8*(l/16))", "1024*c + 2*((l%16)*32 + 8*(l/16)) + 1024", "¬ (Layout.bRead 0 0 + 16 ≤ 1024)"),
        }
        for name, (old, new, counterexample) in mutants.items():
            if theory.count(old) != 1:
                raise RuntimeError("ambiguous proof mutation")
            negative = proof_dir / f"Mutant{name}.lean"
            negative.write_text(theory.replace(old, new) + f"\ntheorem counterexample_{name} : {counterexample} := by decide\n#print axioms counterexample_{name}\n")
            log = proof_dir / f"negative-{name}.log"
            with log.open("w") as stream:
                completed = subprocess.run(lean_command + [str(negative)], cwd=proof_dir, stdout=stream, stderr=subprocess.STDOUT, timeout=120, check=False)
            if completed.returncode == 0 or f"'counterexample_{name}' does not depend on any axioms" not in log.read_text():
                raise RuntimeError("Lean negative control did not fail with a checked counterexample")
        proof_record.update(status="Proved", axioms=axiom_audit, binding_sha256=digest(proof_dir/"Bound.lean"),
                            model_olean_sha256=digest(proof_dir/"Layout.olean"), binding_olean_sha256=digest(proof_dir/"Bound.olean"),
                            negative_controls="row and B mutants rejected; concrete counterexamples kernel-checked")
        save(out / "layout-proof.json", proof_record)
        checks.append({"name": "Lean_IR_layout_binding_and_negative_controls", "passed": True})
        phase_seconds["ir_layout_proof"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()

        schedule_theory = (HERE/"Schedule.lean").read_text()
        (proof_dir/"Schedule.lean").write_text(schedule_theory)
        sync_record = {
            "status": "Unknown", "plan_sha256": digest(snapshot), "model_sha256": digest(HERE/"Schedule.lean"),
            "scope": "conditional IR completion ordering, not emitted ISA ordering, values, register hazards, termination or complete race freedom",
            "assumptions": ["completed uniform finite epochs in two waves", "in-wave issue/control-return order and uniform iteration order",
                            "class-specific zero drains", "full-workgroup barrier arrival/return order", "aggregate completion of all lane/column effects"],
            "nonvacuity": "lockstep is a consistency witness, never selected as the actual GPU execution",
        }
        save(out/"sync-proof.json", sync_record)
        command(lean_command + ["-o", "Schedule.olean", "Schedule.lean"], proof_dir/"schedule.log", timeout=120, cwd=proof_dir)
        op_names = {"load_a": "loadA", "load_b": "loadB", "wait_vmem": "waitVM", "store_a": "storeA", "store_b": "storeB",
                    "wait_lds": "waitLDS", "barrier_publish": "publish", "read_a": "readA", "read_b": "readB", "mfma": "mfma", "barrier_retire": "retire"}
        ops = [op_names[item["op"]] for item in plan["loop"]["body"]]
        sync_names = ["body_valid", "scope_bound", "execution_exists", "store_ready", "published", "retired", "operands_ready", "without_vm_rejected", "without_retire_rejected"]
        sync = f'''import Schedule
namespace BoundSync
open Schedule Schedule.Op
def body : List Op := [{', '.join(ops)}]
def epochs : Nat := {plan['loop']['iterations']}
def columns : Nat := {columns}
theorem body_valid : Valid body := by decide
theorem scope_bound : epochs = {K}/32 ∧ 0 < epochs ∧ (columns=1 ∨ columns=2 ∨ columns=4) ∧
    {plan['wave_size']}=64 ∧ {plan['block'][0]}=128 ∧ {plan['block'][1]}=1 ∧ {plan['block'][2]}=1 := by decide
theorem execution_exists : Nonempty (Execution body epochs) := ⟨lockstep body epochs⟩
theorem store_ready (e : Execution body epochs) (w : Fin 2) (q : Nat) (b : Bool)
    (hq : q < epochs) (ha : active w (store b)) :
    e.complete w q (load b) < e.issue w q (pos body (store b)) :=
  global_ready_before_store body_valid e w q b hq ha
theorem published (e : Execution body epochs) (producer consumer : Fin 2) (q : Nat) (a b : Bool)
    (hq : q < epochs) (ha : active producer (store a)) :
    e.complete producer q (store a) < e.issue consumer q (pos body (read b)) :=
  publication body_valid e producer consumer q a b hq ha
theorem retired (e : Execution body epochs) (reader producer : Fin 2) (q : Nat) (a b : Bool)
    (hq : q+1 < epochs) (ha : active producer (store b)) :
    e.complete reader q (read a) < e.issue producer (q+1) (pos body (store b)) :=
  retirement body_valid e reader producer q a b hq ha
theorem operands_ready (e : Execution body epochs) (w : Fin 2) (q : Nat) (b : Bool) (hq : q < epochs) :
    e.complete w q (read b) < e.issue w q (pos body mfma) :=
  operands_ready_before_mfma body_valid e w q b hq
theorem without_vm_rejected : ¬ Valid (body.filter (· != waitVM)) := by decide
theorem without_retire_rejected : ¬ Valid (body.filter (· != retire)) := by decide
'''
        sync += "\n".join("#print axioms " + name for name in sync_names) + "\nend BoundSync\n"
        (proof_dir/"SyncBound.lean").write_text(sync)
        try:
            command(lean_command + ["-o", "SyncBound.olean", "SyncBound.lean"], proof_dir/"sync-bound.log", timeout=120, cwd=proof_dir)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            sync_record.update(status="Timeout" if isinstance(exc, subprocess.TimeoutExpired) else "Unknown", reason="actual schedule binding not established")
            save(out/"sync-proof.json", sync_record)
            raise ValueError("required IR schedule proof not established") from exc
        schedule_names = re.findall(r"(?m)^#print axioms (\w+)$", schedule_theory)
        if len(schedule_names) != 21:
            raise RuntimeError("unexpected synchronization theorem set")
        sync_audit = audit_axioms(proof_dir/"schedule.log", "Schedule", schedule_names)
        sync_audit.update(audit_axioms(proof_dir/"sync-bound.log", "BoundSync", sync_names))
        sync_record.update(status="Proved", axioms=sync_audit, operations=ops, epochs=plan["loop"]["iterations"], columns=columns,
                           binding_sha256=digest(proof_dir/"SyncBound.lean"), model_olean_sha256=digest(proof_dir/"Schedule.olean"),
                           binding_olean_sha256=digest(proof_dir/"SyncBound.olean"), negative_controls="actual-list missing VM/retire predicates rejected; not hardware-race counterexamples")
        save(out/"sync-proof.json", sync_record)
        checks.append({"name": "Lean_IR_conditional_synchronization", "passed": True})
        phase_seconds["ir_sync_proof"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()

        # Tensor tests and public APIs below use the frozen logical problem.
        M, N, K = shape
        needs_padding = shape != kernel_shape
        import torch

        if not os.environ.get("HEIR_ALLOCATION_ID") or not os.environ.get("HEIR_IMAGE_ID"):
            raise RuntimeError("missing task-launcher allocation/image provenance")
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm GPU unavailable")
        torch.cuda.set_device(0)
        props = torch.cuda.get_device_properties(0)
        arch = props.gcnArchName
        if arch.split(":")[0] != "gfx950" or "MI355X" not in props.name:
            raise RuntimeError(f"unsupported device: {props.name} / {arch}")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        environment = {
            **identity, "campaign_root": os.environ.get("EVOX_RUN_ROOT") or None,
            "allocation_id": os.environ["HEIR_ALLOCATION_ID"],
            "device_name": props.name, "architecture": arch, "torch": torch.__version__,
            "hip": torch.version.hip, "python": sys.version,
            "allow_tf32": False, "allow_bf16_reduced_precision_reduction": False,
            "numerical_reference": "dtype-preserving torch BF16 A @ W.T",
            "uid": os.getuid(), "user": os.environ.get("USER"),
            "shape": list(shape), "kernel_shape": list(kernel_shape),
            "candidate_lowering": "zero_pad_crop" if needs_padding else "direct",
            "plan_sha256": digest(snapshot), "started_at_unix": time.time(),
            "device_uuid": str(getattr(props, "uuid", "unavailable")),
        }
        save(out / "environment.json", environment)
        check_baseline(out, "environment.json", {key: environment[key] for key in
            ("device_name", "architecture", "torch", "hip", "python", "device_uuid", "allow_tf32", "allow_bf16_reduced_precision_reduction")})
        checks.append({"name": "gfx950_MI355X_runtime", "passed": True})

        phase_seconds["static_environment"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        source = out / "kernel.hip.cpp"
        source.write_text(emit(plan))
        binary = out / "kernel.hsaco"
        tools = {name: shutil.which(name) for name in ("hipcc", "llvm-objdump", "llvm-readobj", "clang-offload-bundler")}
        if not all(tools.values()):
            raise RuntimeError(f"missing SDK tools on PATH: {tools}")
        environment["tools"] = tools
        environment["rocm_path"] = os.environ.get("ROCM_PATH")
        save(out / "environment.json", environment)
        hipcc = tools["hipcc"]
        command([hipcc, "--version"], out / "compiler-version.log")
        bundle = out / "kernel.bundle.hsaco"
        command([hipcc, "-O3", "-fno-fast-math", "-ffp-contract=off", "--offload-arch=gfx950", "--genco", str(source), "-o", str(bundle)], out / "compile.log")
        if bundle.read_bytes().startswith(b"\x7fELF"):
            shutil.copyfile(bundle, binary)
        else:
            bundler = tools["clang-offload-bundler"]
            command([bundler, "--type=o", f"--input={bundle}", "--list"], out / "bundle-list.txt")
            target = "hipv4-amdgcn-amd-amdhsa--gfx950"
            if target not in (out/"bundle-list.txt").read_text().splitlines():
                raise RuntimeError("missing exact gfx950 bundle entry")
            command([bundler, "--type=o", "--unbundle", f"--targets={target}", f"--input={bundle}", f"--output={binary}"], out / "unbundle.log")
        if not binary.read_bytes().startswith(b"\x7fELF"):
            raise RuntimeError("kernel code object is not ELF")
        command([tools["llvm-objdump"], "-d", "--mcpu=gfx950", str(binary)], out / "isa.txt")
        command([tools["llvm-readobj"], "--file-headers", "--program-headers", "--symbols", "--notes", str(binary)], out / "metadata.txt")
        isa = (out / "isa.txt").read_text()
        if "<heir_gemm>:" not in isa:
            raise RuntimeError("missing heir_gemm disassembly symbol")
        gemm_isa = isa.split("<heir_gemm>:", 1)[1].split("<heir_mfma>:", 1)[0]
        mnemonics = ["v_mfma_f32_16x16x32_bf16", "s_barrier", "s_waitcnt", "ds_read", "ds_write"]
        missing = [word for word in mnemonics if word not in gemm_isa]
        if missing:
            raise RuntimeError(f"missing expected ISA smoke features: {missing}")
        save(out / "artifact.json", {
            "source_sha256": digest(source), "bundle_sha256": digest(bundle), "code_object_sha256": digest(binary),
            "ir_layout_proof_sha256": digest(out/"layout-proof.json"),
            "ir_sync_proof_sha256": digest(out/"sync-proof.json"),
            "isa_sha256": digest(out/"isa.txt"), "metadata_sha256": digest(out/"metadata.txt"),
            "gemm_launch": {"grid": plan["grid"], "block": plan["block"], "dynamic_lds_bytes": 0},
            "inspection": "mnemonic-presence smoke check only; not translation validation",
            "kernel_formal_proof": "not_implemented", "hardware_numeric_semantics": "unknown",
        })
        checks.append({"name": "compiled_artifact_ISA_smoke", "passed": True})
        phase_seconds["compile_inspect"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()

        # Reuse PyTorch's loaded SONAME; the SDK's unversioned path loads a second runtime.
        hip = ctypes.CDLL("libamdhip64.so.7")
        environment["hip_binding"] = "libamdhip64.so.7"
        ptr = ctypes.c_void_p
        hip.hipModuleLoad.argtypes = [ctypes.POINTER(ptr), ctypes.c_char_p]
        hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ptr), ptr, ctypes.c_char_p]
        hip.hipModuleLaunchKernel.argtypes = [ptr] + [ctypes.c_uint]*7 + [ptr, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
        hip.hipModuleUnload.argtypes = [ptr]
        hip.hipGetErrorString.argtypes = [ctypes.c_int]
        hip.hipGetErrorString.restype = ctypes.c_char_p
        module = ptr()

        def hip_check(status, operation):
            if status:
                raise RuntimeError(f"{operation}: HIP {status}: {hip.hipGetErrorString(status).decode()}")

        bus_id = ctypes.create_string_buffer(32)
        hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        hip_check(hip.hipDeviceGetPCIBusId(bus_id, len(bus_id), 0), "hipDeviceGetPCIBusId")
        environment["hip_ordinal_0_pci_bus_id"] = bus_id.value.decode()
        save(out / "environment.json", environment)
        hip_check(hip.hipModuleLoad(ctypes.byref(module), os.fsencode(binary)), "hipModuleLoad")
        graphs = {}
        try:
            functions = {}
            for name in ("heir_gemm", "heir_mfma"):
                fn = ptr()
                hip_check(hip.hipModuleGetFunction(ctypes.byref(fn), module, name.encode()), f"hipModuleGetFunction({name})")
                functions[name] = fn

            def launch(name, a, w, c):
                pointers = (ptr*3)(a.data_ptr(), w.data_ptr(), c.data_ptr())
                arguments = (ptr*3)(*[ctypes.addressof(pointers) + i*ctypes.sizeof(ptr) for i in range(3)])
                grid, block = (plan["grid"], plan["block"]) if name == "heir_gemm" else ((1, 1, 1), (64, 1, 1))
                hip_check(hip.hipModuleLaunchKernel(functions[name], *grid, *block, 0, ptr(torch.cuda.current_stream().cuda_stream), arguments, None), f"hipModuleLaunchKernel({name})")

            workspace_start = time.perf_counter()
            pad_a = pad_w = pad_guard = pad_c = None
            pad_storage = set()
            if needs_padding:
                km, kn, kk = kernel_shape
                pad_a = torch.zeros((km,kk), dtype=torch.bfloat16, device="cuda")
                pad_w = torch.zeros((kn,kk), dtype=torch.bfloat16, device="cuda")
                pad_guard = torch.full((km*kn+16,), -8., dtype=torch.bfloat16, device="cuda")
                pad_c = pad_guard[8:-8].view(km,kn)
                validate_inputs(torch, pad_a, pad_w, pad_c, kernel_shape)
                pad_storage = {x.untyped_storage().data_ptr() for x in (pad_a, pad_w, pad_guard)}
            torch.cuda.synchronize()
            save(out/"lowering.json", {"logical_shape": list(shape), "kernel_shape": list(kernel_shape),
                "kind": "zero_pad_copy_kernel_crop_copy" if needs_padding else "direct",
                "workspace_setup_seconds": time.perf_counter()-workspace_start,
                "scope": "IR proofs cover aligned kernel only; adapter operations are dynamically tested"})

            def run_candidate(aa, ww, cc):
                if tuple(aa.shape) != (M,K) or tuple(ww.shape) != (N,K) or tuple(cc.shape) != (M,N):
                    raise ValueError("runtime_contract: logical execution shape mismatch")
                if not needs_padding:
                    launch("heir_gemm", aa, ww, cc)
                    return cc
                if any(x.untyped_storage().data_ptr() in pad_storage for x in (aa, ww, cc)):
                    raise ValueError("runtime_contract: logical/scratch alias")
                pad_a.zero_()
                pad_w.zero_()
                pad_a[:M,:K].copy_(aa)
                pad_w[:N,:K].copy_(ww)
                launch("heir_gemm", pad_a, pad_w, pad_c)
                cc.copy_(pad_c[:M,:N])
                return cc

            # Exact binary fractions isolate lane/bit mapping from output rounding.
            torch.manual_seed(17)
            for k in range(-1, 32):
                if k == -1:
                    a, w = make_inputs(torch, (16,16,32), "binary")
                else:
                    a = torch.zeros((16,32), dtype=torch.bfloat16, device="cuda")
                    w = torch.zeros_like(a)
                    a[:,k] = torch.arange(1,17,device="cuda").float()/16
                    w[:,k] = torch.arange(16,0,-1,device="cuda").float()/16
                c = torch.full((16,16), float("nan"), device="cuda")
                launch("heir_mfma", a, w, c)
                torch.testing.assert_close(c, a.float() @ w.float().T, rtol=0, atol=0)
            torch.cuda.synchronize()
            checks.append({"name": "MFMA_lane_packing_33_litmus_cases", "passed": True})

            cases = []
            case_names = ["random_0", "random_1", "zero", "one", "k31", "k32", f"k{K-1}"]
            case_names += [f"cancel{shift}_e{exponent}" for shift in (0, 1) for exponent in (16, 17, 18, 19)]
            for case in case_names:
                a, w = make_inputs(torch, shape, case)
                save(out / "active-case.json", {"case": case, "shape": list(shape), "rtol": 1e-2, "atol": 1e-2})
                guarded = torch.full((M*N+16,), -8., dtype=torch.bfloat16, device="cuda")
                c = guarded[8:-8].view(M,N)
                c.fill_(float("nan"))
                a_before, w_before = a.clone(), w.clone()
                validate_inputs(torch, a, w, c, shape)
                reference = a @ w.T
                if needs_padding:
                    pad_c.fill_(float("nan"))
                run_candidate(a, w, c)
                max_error = (c.float()-reference.float()).abs().max().item()
                save(out / "active-case.json", {"case": case, "shape": list(shape), "rtol": 1e-2, "atol": 1e-2,
                     "actual_first": str(c[0,0].item()), "reference_first": str(reference[0,0].item()), "max_abs_error": str(max_error)})
                try:
                    torch.testing.assert_close(c, reference, rtol=1e-2, atol=1e-2)
                except AssertionError:
                    diagnosis = {"case": case, "shape": list(shape), "original_rejection_preserved": True}
                    try:
                        if case.startswith("cancel"):
                            shift, exponent = map(int, case.removeprefix("cancel").split("_e"))
                            diagnosis["exact_recipe_dot"] = str(Fraction(K-2*(K//4+shift), 2**exponent))
                        diagnosis["fp64_first_dot_diagnostic"] = (a[0].double()*w[0].double()).sum().item()
                        diagnosis["reference_first_repeats"] = [(a @ w.T)[0,0].item() for _ in range(3)]
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                            with torch.profiler.record_function("numeric-failure/reference"):
                                repeated_reference = a @ w.T
                            with torch.profiler.record_function("numeric-failure/candidate"):
                                run_candidate(a, w, c)
                            torch.cuda.synchronize()
                        trace = out / "numeric-failure-trace.json"
                        prof.export_chrome_trace(str(trace))
                        diagnosis["reference_first_profiled"] = repeated_reference[0,0].item()
                        diagnosis["candidate_first_profiled"] = c[0,0].item()
                        diagnosis["kernels"] = ordered_kernels(json.loads(trace.read_text())["traceEvents"])
                    except Exception as diagnostic_error:
                        diagnosis["diagnostic_error"] = str(diagnostic_error)
                    save(out / "numeric-failure.json", diagnosis)
                    raise
                first = c.clone()
                for _ in range(3):
                    c.fill_(float("nan"))
                    if needs_padding:
                        pad_c.fill_(float("nan"))
                    run_candidate(a, w, c)
                    if not torch.equal(c.view(torch.int16), first.view(torch.int16)):
                        raise ValueError(f"candidate_contract: non-deterministic output in {case}")
                if not torch.equal(a.view(torch.int16), a_before.view(torch.int16)) or not torch.equal(w.view(torch.int16), w_before.view(torch.int16)):
                    raise ValueError(f"candidate_contract: input bits modified in {case}")
                if not bool((guarded[:8] == -8).all() & (guarded[-8:] == -8).all()):
                    raise ValueError(f"candidate_contract: output guard overwritten in {case}")
                if needs_padding:
                    validate_inputs(torch, pad_a, pad_w, pad_c, kernel_shape)
                    if not bool(torch.isfinite(pad_c).all() & (pad_guard[:8] == -8).all() & (pad_guard[-8:] == -8).all()) or any(not bool(x.eq(0).all()) for x in (pad_c[M:,:], pad_c[:M,N:])):
                        raise ValueError("runtime_contract: physical output coverage/guard")
                    if not torch.equal(pad_a[:M,:K], a) or not torch.equal(pad_w[:N,:K], w) or any(not bool(x.view(torch.int16).eq(0).all()) for x in (pad_a[M:,:], pad_a[:M,K:], pad_w[N:,:], pad_w[:N,K:])):
                        raise ValueError("runtime_contract: zero-padding or copied inputs modified")
                cases.append({"case": case, "max_abs_error": max_error,
                    "actual_first": str(c[0,0].item()), "reference_first": str(reference[0,0].item()),
                    "reference_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "reference_allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction})
            save(out / "correctness.json", {"cases": cases, "rtol": 1e-2, "atol": 1e-2, "repeats": 4})
            checks.append({"name": "GEMM_cases_repeats_guards_inputs", "passed": True})

            # Runtime rejection happens before dispatch; invalid inputs never reach the kernel.
            for bad in (float("nan"), float("inf"), -0.0, 2.0, 2.0**-133):
                invalid = a.clone()
                invalid[0,0] = bad
                try:
                    validate_inputs(torch, invalid, w, c, shape)
                except ValueError:
                    pass
                else:
                    raise RuntimeError(f"accepted invalid input {bad}")
            misaligned = torch.zeros(M*K+1, dtype=torch.bfloat16, device="cuda")[1:].view(M,K)
            try:
                validate_inputs(torch, misaligned, w, c, shape)
            except ValueError:
                pass
            else:
                raise RuntimeError("accepted misaligned base")
            noncontiguous = a.T.contiguous().T
            if (noncontiguous.shape != a.shape or noncontiguous.dtype != a.dtype
                    or noncontiguous.device != a.device or noncontiguous.data_ptr() % 16
                    or noncontiguous.is_contiguous() or not torch.equal(noncontiguous, a)):
                raise RuntimeError("invalid same-shape stride-negative fixture")
            validate_inputs(torch, noncontiguous.contiguous(), w, c, shape)
            try:
                validate_inputs(torch, noncontiguous, w, c, shape)
            except ValueError as exc:
                if str(exc) != "runtime_contract: strides":
                    raise RuntimeError("stride fixture rejected by the wrong gate") from exc
            else:
                raise RuntimeError("accepted same-shape noncontiguous input")
            checks.append({"name": "runtime_same_shape_stride_rejection", "passed": True})

            shared = torch.zeros(M*K+M*N, dtype=torch.bfloat16, device="cuda")
            shared_a, shared_c = shared[:M*K].view(M,K), shared[M*K:].view(M,N)
            for aa, ww, cc in ((a.float(),w,c), (a[:1],w,c), (a,w,a), (shared_a,w,shared_c)):
                try:
                    validate_inputs(torch, aa, ww, cc, shape)
                except ValueError:
                    pass
                else:
                    raise RuntimeError("accepted invalid shape/dtype/alias/storage")
            checks.append({"name": "runtime_domain_alignment_shape_alias_rejections", "passed": True})
            try:
                run_candidate(a[:1], w, c)
            except ValueError as exc:
                if str(exc) != "runtime_contract: logical execution shape mismatch":
                    raise
            else:
                raise RuntimeError("logical execution binding accepted the wrong shape")
            checks.append({"name": "logical_execution_shape_rejection", "passed": True})

            phase_seconds["load_correctness"] = time.perf_counter() - phase_start
            phase_start = time.perf_counter()
            turbo_module = importlib.import_module("primus_turbo.pytorch.ops.gemm")
            backend = importlib.import_module("primus_turbo.pytorch.core.backend")
            backend.GlobalBackendManager.set_auto_tune(False)
            backend.GlobalBackendManager.set_gemm_backend(backend.BackendType.HIPBLASLT, auto_tune=False)
            baseline_name = "torch_ref" if needs_padding else "turbo"
            baseline_source = torch.__file__ if needs_padding else turbo_module.__file__
            save(out / "baseline.json", {
                "callable": "torch.matmul" if needs_padding else "primus_turbo.pytorch.ops.gemm",
                "backend": "PyTorch logical oracle" if needs_padding else "HIPBLASLT", "autotune": None if needs_padding else False,
                "version": torch.__version__ if needs_padding else importlib.metadata.version("primus-turbo"),
                "source": baseline_source, "source_sha256": digest(Path(baseline_source)),
                "torch_diagnostic": "torch.mm(A, W.T, out=preallocated_output)",
                "logical_shape": list(shape), "kernel_shape": list(kernel_shape),
            })
            torch.manual_seed(101)
            a, w = make_inputs(torch, shape, "binary")
            c = torch.empty((M,N), dtype=torch.bfloat16, device="cuda")
            reference = torch.empty_like(c)
            validate_inputs(torch, a, w, c, shape)
            calls = {
                "candidate": lambda: run_candidate(a, w, c),
                baseline_name: (lambda: a @ w.T) if needs_padding else (lambda: turbo_module.gemm(a, w, trans_b=True, out_dtype=torch.bfloat16)),
                "torch": lambda: torch.mm(a, w.T, out=reference),
            }
            outputs = {}
            captured_calls = 20
            for name, call in calls.items():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(5):
                        value = call()
                torch.cuda.synchronize()
                graphs[name] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[name], stream=stream):
                    for _ in range(captured_calls):
                        value = call()
                outputs[name] = c if name == "candidate" else value
                graphs[name].replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(outputs[name], a @ w.T, rtol=1e-2, atol=1e-2)
            checks.append({"name": "declared_reference_and_graph_capture_correctness", "passed": True})
            phase_seconds["baseline_warmup_capture"] = time.perf_counter() - phase_start
            phase_start = time.perf_counter()
            samples = {name: [] for name in calls}
            for repetition in range(30):
                a.copy_((torch.randint(-8,9,a.shape,device="cuda").float()/8).bfloat16())
                w.copy_((torch.randint(-8,9,w.shape,device="cuda").float()/8).bfloat16())
                order = list(calls) if repetition % 2 == 0 else list(reversed(calls))
                for name in order:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    graphs[name].replay()
                    end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end) / captured_calls)
                golden = a @ w.T
                for output in outputs.values():
                    torch.testing.assert_close(output, golden, rtol=1e-2, atol=1e-2)
            save(out / "timing.json", {
                "protocol": "graph-v1: 30 alternating triplets; 5 eager warmups; 20 calls/capture; fresh inputs per replay; warmed repeated-input graph latency per call, not E2E or zero-overhead device time",
                "captured_calls": captured_calls, "samples_ms_per_call": samples,
                "logical_shape": list(shape), "kernel_shape": list(kernel_shape),
                "candidate_scope": "entire logical call, including zero-pad/input copies/kernel/crop-copy when configured", 
            })
            medians = {name + "_ms": statistics.median(values) for name, values in samples.items()}
            if not all(math.isfinite(x) and x > 0 for x in medians.values()):
                raise RuntimeError("invalid graph timing")
            checks.append({"name": "paired_graph_timing_and_fresh_input_correctness", "passed": True})
            phase_seconds["graph_timing"] = time.perf_counter() - phase_start
            phase_start = time.perf_counter()

            dispatch = {}
            for name, call in calls.items():
                dispatch[name] = {}
                for mode in ("eager", "graph"):
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                        with torch.profiler.record_function(name + "/" + mode):
                            value = call() if mode == "eager" else graphs[name].replay()
                        torch.cuda.synchronize()
                    trace = out / f"{name}-{mode}-trace.json"
                    prof.export_chrome_trace(str(trace))
                    events = json.loads(trace.read_text())["traceEvents"]
                    kernels = [{"name": e["name"], "start_us": e["ts"], "duration_us": e["dur"]} for e in ordered_kernels(events)]
                    if not kernels:
                        raise RuntimeError(f"missing/invalid GPU kernel trace: {name}/{mode}")
                    if name == "candidate":
                        expected_count = 1 if mode == "eager" else captured_calls
                        if sum("heir_gemm" in k["name"] for k in kernels) != expected_count:
                            raise RuntimeError("candidate trace does not identify every logical invocation")
                        if not needs_padding and any("heir_gemm" not in k["name"] for k in kernels):
                            raise RuntimeError("unexpected direct-kernel dispatch")
                        if needs_padding and mode == "eager" and not {"aten::zero_", "aten::copy_"} <= {e.get("name") for e in events}:
                            raise RuntimeError("padding/copy pipeline missing from candidate trace")
                    if name == "turbo" and mode == "eager" and not any("hipblaslt_gemm" in e.get("name", "") for e in events):
                        raise RuntimeError("Turbo trace did not attest hipblaslt_gemm dispatch")
                    if name == "torch_ref" and mode == "eager" and not any(e.get("name") == "aten::mm" for e in events):
                        raise RuntimeError("logical PyTorch baseline dispatch not attested")
                    dispatch[name][mode] = kernels
                eager_names = sorted(k["name"] for k in dispatch[name]["eager"]) * captured_calls
                if sorted(eager_names) != sorted(k["name"] for k in dispatch[name]["graph"]):
                    raise RuntimeError(f"eager/captured dispatch differs: {name}")
            save(out / "dispatch.json", dispatch)
            checks.append({"name": "dynamic_eager_graph_dispatch_profile", "passed": True})
            result["profile"] = {
                "status": "ok", "artifacts": [str(out / "dispatch.json")] + [str(p) for p in sorted(out.glob("*-trace.json"))],
                "metrics": {
                    **{name + "_kernel_median_us": statistics.median(k["duration_us"] for k in modes["graph"] if name != "candidate" or "heir_gemm" in k["name"]) for name, modes in dispatch.items()},
                    **{name + "_kernel_sum_us_per_call": sum(k["duration_us"] for k in modes["graph"])/captured_calls for name, modes in dispatch.items()},
                },
                "summary": "Primary eager/captured dispatch attested; later module gates are separate. Durations are diagnostic, not hardware-counter proof.",
            }
            phase_seconds["dispatch_profile"] = time.perf_counter() - phase_start
            phase_start = time.perf_counter()

            linear_module = importlib.import_module("primus_turbo.pytorch.modules.linear")
            linear = linear_module.Linear(K, N, bias=False, device=a.device, dtype=torch.bfloat16).eval().requires_grad_(False)
            linear.weight.copy_(w)
            seam_owner = linear_module
            original_gemm, original_forward = seam_owner.gemm, linear_module.Linear.forward
            module_guard = torch.full((M*N+16,), -8., dtype=torch.bfloat16, device=a.device)
            module_c = module_guard[8:-8].view(M, N)
            validate_inputs(torch, a, linear.weight, module_c, shape)
            a_before, weight_before = a.clone(), linear.weight.clone()
            seam_hits = [0]

            def module_gemm(aa, bb, trans_a, trans_b, out_dtype):
                if (trans_a is not False or trans_b is not True or out_dtype not in (None, torch.bfloat16)
                        or aa.requires_grad or bb.requires_grad or getattr(linear, "use_bias", False)
                        or (getattr(linear, "bias", None) is not None and linear.bias.numel() != 0)
                        or aa.data_ptr() != a.data_ptr() or bb.data_ptr() != linear.weight.data_ptr()
                        or tuple(aa.shape) != (M,K) or tuple(bb.shape) != (N,K)
                        or aa.dtype != a.dtype or bb.dtype != w.dtype
                        or aa.device != a.device or bb.device != a.device
                        or aa.stride() != (K,1) or bb.stride() != (K,1)):
                    raise ValueError("runtime_linear: unsupported bound inference call")
                seam_hits[0] += 1
                run_candidate(aa, bb, module_c)
                return module_c

            def module_candidate(x):
                seam_owner.gemm = module_gemm
                try:
                    with torch.no_grad():
                        return linear(x)
                finally:
                    seam_owner.gemm = original_gemm

            leading = (M//2, 2) if M % 2 == 0 else (M, 1)
            module_input = a.view(*leading, K)
            module_cases = []
            for x in (a, module_input):
                with torch.no_grad():
                    expected = (x.reshape(-1,K) @ linear.weight.T).view(*x.shape[:-1],N) if needs_padding else linear(x)
                module_c.fill_(float("nan"))
                actual = module_candidate(x)
                if actual.shape != expected.shape or actual.dtype != expected.dtype:
                    raise ValueError("runtime_linear: output ABI mismatch")
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
                module_cases.append({"input_shape": list(x.shape), "output_shape": list(actual.shape), "max_abs_error": (actual.float()-expected.float()).abs().max().item()})
            hits_before = seam_hits[0]
            try:
                module_gemm(a, linear.weight, True, True, torch.bfloat16)
            except ValueError as exc:
                if str(exc) != "runtime_linear: unsupported bound inference call":
                    raise
            else:
                raise ValueError("runtime_linear: unsupported transpose accepted")
            if seam_hits[0] != hits_before:
                raise RuntimeError("unsupported module call reached kernel dispatch")
            module_stream = torch.cuda.Stream()
            module_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(module_stream):
                module_candidate(module_input)
            torch.cuda.synchronize()
            graphs["module"] = torch.cuda.CUDAGraph()
            hits_before = seam_hits[0]
            with torch.cuda.graph(graphs["module"], stream=module_stream):
                module_graph_output = module_candidate(module_input)
            if seam_hits[0] != hits_before + 1:
                raise RuntimeError("module graph did not capture the candidate seam once")
            hits_before = seam_hits[0]
            a.fill_(0.5)
            linear.weight.fill_(0.25)
            with torch.no_grad():
                refreshed_expected = (a @ linear.weight.T).view(*leading,N) if needs_padding else linear(module_input)
            module_c.fill_(float("nan"))
            graphs["module"].replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(module_graph_output, refreshed_expected, rtol=1e-2, atol=1e-2)
            if not bool((a == 0.5).all() & (linear.weight == 0.25).all()):
                raise ValueError("runtime_linear: refreshed inputs modified")
            a.copy_(a_before)
            linear.weight.copy_(weight_before)
            if seam_hits[0] != hits_before:
                raise RuntimeError("graph replay unexpectedly invoked the Python adapter")
            for mode in ("eager", "graph"):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                    with torch.profiler.record_function("TurboLinear/" + mode):
                        if mode == "eager":
                            module_candidate(module_input)
                        else:
                            graphs["module"].replay()
                    torch.cuda.synchronize()
                trace = out / f"module-{mode}-trace.json"
                prof.export_chrome_trace(str(trace))
                events = json.loads(trace.read_text())["traceEvents"]
                kernels = [e["name"] for e in ordered_kernels(events)]
                expected_kernels = [k["name"] for k in dispatch["candidate"]["eager"]]
                save(out/f"module-{mode}-dispatch.json", {"observed": kernels, "expected": expected_kernels, "order": "GPU start timestamp"})
                if kernels != expected_kernels:
                    raise RuntimeError("real module pipeline differs from candidate dispatch")
            if linear_module.gemm is not original_gemm or linear_module.Linear.forward is not original_forward:
                raise RuntimeError("module callable restoration failed")
            if not torch.equal(a.view(torch.int16), a_before.view(torch.int16)) or not torch.equal(linear.weight.view(torch.int16), weight_before.view(torch.int16)) or not bool((module_guard[:8] == -8).all() & (module_guard[-8:] == -8).all()):
                raise ValueError("runtime_linear: input/weight/guard modified")
            save(out / "module-integration.json", {
                "class": "primus_turbo.pytorch.modules.linear.Linear", "source": linear_module.__file__,
                "source_sha256": digest(Path(linear_module.__file__)), "bias": False, "autograd": False,
                "cases": module_cases, "seam_hits": seam_hits[0], "graph_capture_hits": 1,
                "reference_kind": "logical_torch_oracle" if needs_padding else "unmodified_module", "native_raw_reference_tested": not needs_padding,
                "graph_replay_python_hits": 0, "graph_inputs_refreshed": True,
                "binding_restored": True, "forward_unchanged": True,
                "scope": "installed standalone Turbo Linear with prevalidated bound buffers; not Primus/Megatron or training",
            })
            checks.append({"name": "real_Turbo_Linear_forward_and_capture", "passed": True})
            phase_seconds["module_integration"] = time.perf_counter() - phase_start
            phase_start = time.perf_counter()
            graphs.pop("module")

            primus_module = importlib.import_module("primus.backends.megatron.core.extensions.primus_turbo")
            mega_config = importlib.import_module("megatron.core.transformer.transformer_config")
            mega_globals = importlib.import_module("megatron.training.global_vars")
            mega_te = importlib.import_module("megatron.core.extensions.transformer_engine")
            external_sources = {mod.__file__: digest(Path(mod.__file__)) for mod in (primus_module, mega_config, mega_globals, mega_te)}
            check_baseline(out, "primus-integration.json", {"source_sha256": external_sources})
            mega_globals.set_args(argparse.Namespace(offload=False, offload_ops=[], patch_primus_pipeline=False,
                pp_algorithm=None, patch_zero_bubble=False, enable_zero_bubble=False))
            config = mega_config.TransformerConfig(num_layers=1, hidden_size=K, num_attention_heads=1,
                tensor_model_parallel_size=1, bf16=True, params_dtype=torch.bfloat16,
                sequence_parallel=False, gradient_accumulation_fusion=False, tp_comm_overlap=False,
                delay_wgrad_compute=False, cpu_offloading=False, use_cpu_initialization=False,
                init_model_with_meta_device=False, perform_initialization=True, fp8=None, fp4=None)
            linear = primus_module.PrimusTurboLinear(K, N, parallel_mode=None, config=config,
                init_method=config.init_method, bias=False, skip_bias_add=False,
                skip_weight_param_allocation=False, tp_group=None).eval().requires_grad_(False)
            linear.weight.copy_(w)
            validate_inputs(torch, a, linear.weight, module_c, shape)
            primus_weight_before = linear.weight.clone()
            seam_owner = primus_module.primus_turbo_torch.ops
            original_gemm, original_forward = seam_owner.gemm, primus_module.PrimusTurboLinear.forward
            main_grad_before = hasattr(linear.weight, "main_grad")
            seam_hits[0] = 0
            module_c.fill_(float("nan"))
            torch.cuda.synchronize()
            with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function("PrimusTurboLinear/reference"):
                    primus_expected = ((a @ linear.weight.T).view(*leading,N), None) if needs_padding else linear(module_input)
                with torch.profiler.record_function("PrimusTurboLinear/candidate"):
                    primus_actual = module_candidate(module_input)
                torch.cuda.synchronize()
            trace = out / "primus-module-trace.json"
            prof.export_chrome_trace(str(trace))
            for value in (primus_expected, primus_actual):
                if not isinstance(value, tuple) or len(value) != 2 or value[1] is not None or tuple(value[0].shape) != (*leading,N):
                    raise ValueError("PrimusTurboLinear output tuple/shape mismatch")
            torch.testing.assert_close(primus_actual[0], primus_expected[0], rtol=1e-2, atol=1e-2)
            events = json.loads(trace.read_text())["traceEvents"]
            kernels = [e["name"] for e in ordered_kernels(events)]
            required_reference = "aten::mm" if needs_padding else "primus_turbo_cpp_extension::hipblaslt_gemm"
            if sum("heir_gemm" in name for name in kernels) != 1 or not any(required_reference in e.get("name", "") for e in events):
                raise RuntimeError("PrimusTurboLinear reference/candidate dispatch not established")
            if seam_hits[0] != 1 or seam_owner.gemm is not original_gemm or primus_module.PrimusTurboLinear.forward is not original_forward:
                raise RuntimeError("PrimusTurboLinear seam/restoration mismatch")
            if not torch.equal(a.view(torch.int16), a_before.view(torch.int16)) or not torch.equal(linear.weight.view(torch.int16), primus_weight_before.view(torch.int16)) or not bool((module_guard[:8] == -8).all() & (module_guard[-8:] == -8).all()):
                raise ValueError("PrimusTurboLinear modified input/weight/guard")
            if any(digest(Path(path)) != value for path, value in external_sources.items()):
                raise RuntimeError("external integration source changed")
            save(out / "primus-integration.json", {"class": "primus.backends.megatron.core.extensions.primus_turbo.PrimusTurboLinear",
                "source_sha256": external_sources, "megatron_revision": os.environ["HEIR_MEGATRON_REV"],
                "input_shape": list(module_input.shape), "output_shape": list(primus_actual[0].shape),
                "reference_kind": "logical_torch_oracle" if needs_padding else "unmodified_module", "native_raw_reference_tested": not needs_padding,
                "max_abs_error": (primus_actual[0].float()-primus_expected[0].float()).abs().max().item(),
                "kernels": kernels, "seam_hits": seam_hits[0], "binding_restored": True, "forward_unchanged": True,
                "main_grad_before": main_grad_before, "main_grad_after": hasattr(linear.weight, "main_grad"),
                "task_created_main_grad": False, "distributed_initialized": torch.distributed.is_initialized(),
                "scope": "genuine TP1 BF16 no-bias inference layer; real initialization, no quantization/split-wgrad/backward/full-model claim"})
            checks.append({"name": "real_Primus_TurboLinear_inference", "passed": True})
            phase_seconds["primus_integration"] = time.perf_counter() - phase_start
            if any(digest(HERE/name) != value for name, value in trusted.items()):
                raise RuntimeError("trusted source changed during evaluation")
            result["profile"]["artifacts"] = [str(out/"dispatch.json")] + [str(p) for p in sorted(out.glob("*-trace.json"))]
            result["metrics"] = {**medians, "reference_name": baseline_name, "timing_protocol": "graph-v1", "evidence_level": "experimental_tested_with_ir_proofs", "machine_verified": False}
            result["score"] = medians[baseline_name + "_ms"]/medians["candidate_ms"]
            result.update(status="ok", eligible=True, summary="Logical BF16 task passed aligned-kernel IR proofs and full logical numerical/module/pipeline gates; no native-tail or full machine proof.")
        finally:
            failed = sys.exc_info()[0] is not None
            try:
                torch.cuda.synchronize()
                graphs.clear()
                hip_check(hip.hipModuleUnload(module), "hipModuleUnload")
            except Exception as cleanup_error:
                (out / "cleanup-error.txt").write_text(str(cleanup_error))
                if not failed:
                    raise
    except (ValueError, AssertionError) as exc:
        (out / "error-traceback.txt").write_text(traceback.format_exc())
        result.update(status="invalid", eligible=False, score=None, summary=str(exc))
    except Exception as exc:
        (out / "error-traceback.txt").write_text(traceback.format_exc())
        if proof_record is not None and proof_record["status"] == "Unknown":
            proof_record.update(status="Timeout" if isinstance(exc, subprocess.TimeoutExpired) else "Error", reason=str(exc))
            save(out / "layout-proof.json", proof_record)
        if sync_record is not None and sync_record["status"] == "Unknown":
            sync_record.update(status="Timeout" if isinstance(exc, subprocess.TimeoutExpired) else "Error", reason=str(exc))
            save(out/"sync-proof.json", sync_record)
        result.update(status="error", eligible=False, score=None, summary=f"{type(exc).__name__}: {exc}")
    save(out / "phase-times.json", phase_seconds)
    result["artifacts"] = []
    for folder in (out, out/"proof"):
        if folder.is_dir():
            result["artifacts"].extend(str(p) for p in sorted(folder.iterdir()) if p.is_file())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(HERE)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = args.output.parent / (args.output.stem + "-artifacts-" + str(time.time_ns()))
    result = evaluate(args.candidate.resolve(), artifacts)
    sidecars = [Path(str(args.output) + suffix) for suffix in (".allocation.log", ".nodes.log", ".image.json", ".gpu-preflight.log", ".gpu-use.csv")]
    result["artifacts"].extend(str(path) for path in sidecars if path.is_file())
    provenance = artifacts / "evidence-sha256.json"
    save(provenance, {name: digest(Path(name)) for name in result["artifacts"]})
    result["artifacts"].append(str(provenance))
    save(args.output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
