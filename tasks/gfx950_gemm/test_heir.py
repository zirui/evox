import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from heir import check, emit, expression, read_plan
from judge import audit_axioms, check_baseline, evaluate, ordered_kernels

SEED = Path(__file__).with_name("reference_plan.json")


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = read_plan(SEED)

    def reject(self, code):
        with self.assertRaisesRegex(ValueError, code):
            check(self.plan)

    def remove(self, op, occurrence=0):
        body = self.plan["loop"]["body"]
        index = [i for i, item in enumerate(body) if item["op"] == op][occurrence]
        del body[index]

    def test_trace_serialization_order_is_not_execution_order(self):
        names = ["fill", "fill", "copy", "copy", "heir", "copy"]
        events = [{"cat": "kernel", "ph": "X", "name": name, "ts": i, "dur": 1} for i, name in enumerate(names)]
        shuffled = [events[i] for i in (0, 3, 1, 2, 4, 5)]
        self.assertEqual([e["name"] for e in ordered_kernels(shuffled)], names)

    def test_complete_pipeline_comparison_keeps_missing_extra_and_order_checks(self):
        names = ["fill", "fill", "copy", "copy", "heir", "copy"]
        events = [{"cat": "kernel", "ph": "X", "name": name, "ts": i, "dur": 1} for i, name in enumerate(names)]
        early = copy.deepcopy(events)
        early[4]["ts"] = 1.5
        unknown = {"cat": "kernel", "ph": "X", "name": "unknown", "ts": 6, "dur": 1}
        for altered in (events[:4]+events[5:], events[:2]+events[3:], events+[unknown], early):
            self.assertNotEqual([e["name"] for e in ordered_kernels(altered)], names)

    def test_invalid_kernel_trace_metadata_rejected(self):
        base = {"cat": "kernel", "ph": "X", "name": "heir", "ts": 1, "dur": 1}
        for key, value in (("ts", None), ("ts", float("nan")), ("ts", True), ("ts", "1"), ("dur", 0), ("dur", -1), ("dur", float("inf")), ("name", "")):
            with self.assertRaisesRegex(RuntimeError, "invalid GPU kernel event"):
                ordered_kernels([{**base, key: value}])

    def test_axiom_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/"audit.log"
            log.write_text("'Audit.a' depends on axioms: [propext, Quot.sound]\n'Audit.b' does not depend on any axioms\n")
            result = audit_axioms(log, "Audit", ["a", "b"])
            self.assertEqual(set(result["Audit.a"]), {"propext", "Quot.sound"})
            self.assertEqual(result["Audit.b"], [])

    def test_unapproved_axiom_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/"audit.log"
            for axiom in ("sorryAx", "Classical.choice", "Lean.ofReduceBool"):
                log.write_text(f"'Audit.a' depends on axioms: [{axiom}]\n")
                with self.assertRaisesRegex(RuntimeError, "unapproved"):
                    audit_axioms(log, "Audit", ["a"])

    def test_incomplete_or_duplicate_axiom_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/"audit.log"
            a = "'Audit.a' does not depend on any axioms\n"
            b = "'Audit.b' does not depend on any axioms\n"
            for text, names in ((a, ["a", "b"]), (a+a+b, ["a", "b"]), (a+a, ["a", "a"])):
                log.write_text(text)
                with self.assertRaisesRegex(RuntimeError, "incomplete or duplicate"):
                    audit_axioms(log, "Audit", names)

    def test_seed(self):
        result = check(self.plan)
        self.assertEqual(result["lds_bytes"], 3072)
        self.assertEqual(result["output_owners_per_block"], 512)
        self.assertEqual(result["formal_proof"], "not_implemented")

    def test_safe_reorder(self):
        body = self.plan["loop"]["body"]
        body[3], body[4] = body[4], body[3]
        check(self.plan)
        source = emit(self.plan)
        self.assertLess(source.index("// HEIR sb"), source.index("// HEIR sa"))

    def test_relocated_b_slot(self):
        self.plan["lds"]["B"]["base"] = 2064
        self.assertEqual(check(self.plan)["lds_bytes"], 3088)
        self.assertIn("2064u", emit(self.plan))

    def test_column_tiles(self):
        for columns in (1, 2, 4):
            with self.subTest(columns=columns):
                self.plan["column_tiles"] = columns
                self.plan["grid"][0] = 32//columns
                self.plan["lds"]["B"]["bytes"] = 1024*columns
                result = check(self.plan)
                self.assertEqual(result["output_owners_per_block"], 512*columns)
                self.assertEqual(result["lds_bytes"], 2048+1024*columns)
                source = emit(self.plan)
                self.assertEqual(source.count("__builtin_amdgcn_mfma_f32_16x16x32_bf16"), columns+1)
                self.assertIn(f"acc_bits{columns-1}[j]", source)
        self.plan["maps"]["b_read"] = "1024"
        self.reject("lds_access_interval")

    def test_column_tiles_require_storage_and_grid(self):
        self.plan["column_tiles"] = 4
        self.reject("unsupported_contract")
        self.plan["grid"][0] = 8
        self.reject("lds_layout")

    def test_unsupported_column_tiles(self):
        for columns in (True, 0, 3, 8):
            with self.subTest(columns=columns):
                self.plan["column_tiles"] = columns
                self.reject("unsupported_column_tiles")

    def test_projection_contract(self):
        self.plan["contract"] = "bf16_nt_8192_576_7168_v1"
        self.plan["grid"] = [36, 256, 1]
        self.plan["loop"]["iterations"] = 224
        self.assertEqual(check(self.plan)["shape"], [8192, 576, 7168])
        source = emit(self.plan)
        self.assertIn("q<(part+1u)*112u", source)
        self.assertIn("*7168u", source)
        self.assertIn("*576u", source)
        self.plan["loop"]["read_generation"] = "q % 16"
        self.reject("stale_generation")

    def test_partition_contract(self):
        for parts in (1, 2, 4):
            self.plan["loop"]["partitions"] = parts
            self.assertEqual(check(self.plan)["partitions"], parts)
            source = emit(self.plan)
            self.assertIn(f"part<{parts}u", source)
            self.assertIn(f"q<(part+1u)*{16//parts}u", source)
            self.assertIn("total0 += acc0", source)
        for parts in (0, True, 3, 8):
            self.plan["loop"]["partitions"] = parts
            self.reject("unsupported_partitions")

    def test_logical_and_kernel_shapes_are_distinct(self):
        self.plan["contract"] = "bf16_nt_8191_575_7167_padded_v1"
        self.plan["grid"] = [9, 256, 1]
        self.plan["loop"]["iterations"] = 224
        self.plan["loop"]["partitions"] = 4
        self.plan["column_tiles"] = 4
        self.plan["lds"]["B"]["bytes"] = 4096
        checked = check(self.plan)
        self.assertEqual(checked["shape"], [8192, 576, 7168])
        self.assertEqual(checked["logical_shape"], [8191, 575, 7167])
        source = emit(self.plan)
        self.assertIn("*7168u", source)
        self.assertIn("*576u", source)
        self.plan["grid"] = [8, 255, 1]
        self.reject("unsupported_contract")

    def test_holdout_binding(self):
        self.plan["contract"] = "bf16_nt_4096_6144_4096_holdout_v1"
        self.plan["grid"] = [384, 128, 1]
        self.plan["loop"]["iterations"] = 128
        self.assertEqual(check(self.plan)["shape"], [4096, 6144, 4096])
        self.plan["column_tiles"] = 4
        self.plan["grid"][0] = 96
        self.plan["lds"]["B"]["bytes"] = 4096
        self.assertEqual(check(self.plan)["output_owners_per_block"], 2048)

    def test_projection_requires_matching_bindings(self):
        self.plan["contract"] = "bf16_nt_8192_576_7168_v1"
        self.reject("unsupported_contract")
        self.plan["grid"] = [36, 256, 1]
        self.reject("loop_carry")

    def test_unsupported_shape(self):
        self.plan["contract"] = "bf16_nt_129_576_7167_v1"
        self.reject("unsupported_contract")

    def test_target(self):
        self.plan["target"] = "gfx942"
        self.reject("unsupported_contract")

    def test_bool_is_not_integer(self):
        self.plan["mfma"]["controls"][0] = False
        self.reject("unsupported_contract")

    def test_extra_field(self):
        self.plan["trust_me"] = True
        self.reject("schema")

    def test_word_count(self):
        self.plan["operand"]["words"] = 8
        self.reject("unsupported_contract")

    def test_packing(self):
        self.plan["operand"]["packing"] = "bf16_hilo"
        self.reject("unsupported_contract")

    def test_lds_base_overlap(self):
        self.plan["lds"]["B"]["base"] = 16
        self.reject("lds_overlap")

    def test_double_base(self):
        self.plan["maps"]["b_read"] = "2048 + 2 * ((l % 16) * 32 + 8 * (l // 16))"
        self.reject("lds_access_interval")

    def test_global_vector_end(self):
        self.plan["maps"]["a_k"] = "32"
        self.reject("global_access_interval")

    def test_lds_alignment(self):
        self.plan["maps"]["a_copy"] = "2"
        self.reject("lds_access_interval")

    def test_missing_vmem_wait(self):
        self.remove("wait_vmem")
        self.reject("completion_not_established")

    def test_missing_store_wait(self):
        self.remove("wait_lds", 0)
        self.reject("publication_not_established")

    def test_missing_read_wait(self):
        self.remove("wait_lds", 1)
        self.reject("completion_not_established")

    def test_missing_publication(self):
        self.remove("barrier_publish")
        self.reject("publication_not_established")

    def test_missing_retirement(self):
        self.remove("barrier_retire")
        self.reject("loop_end_obligation")

    def test_stale_generation(self):
        self.plan["loop"]["read_generation"] = "0"
        self.reject("stale_generation")

    def test_producer_is_not_fragment(self):
        self.plan["maps"]["a_read"] = self.plan["maps"]["a_copy"]
        self.reject("fragment_map_mismatch")

    def test_duplicate_producer(self):
        self.plan["maps"]["a_copy"] = "0"
        self.reject("producer_collision")

    def test_output_owner(self):
        self.plan["maps"]["c_row"] = "0"
        self.reject("output_owner_mismatch")

    def test_loop_carry(self):
        self.plan["loop"]["carry"] = "zero"
        self.reject("loop_carry")

    def test_partial_wait_and_divergent_barrier_are_unsupported(self):
        for op in ("wait_vmem_3", "barrier_wave0", "raw_asm"):
            with self.subTest(op=op):
                plan = copy.deepcopy(self.plan)
                plan["loop"]["body"][2]["op"] = op
                with self.assertRaisesRegex(ValueError, "unsupported_operation"):
                    check(plan)

    def test_expression_language(self):
        for text in ("__import__('os')", "t.__class__", "[t][0]", "t / 4", "t // 0", "2 ** 32", "True", "-1", "t << 1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                expression(text)

    def test_integer_overflow(self):
        self.plan["maps"]["a_k"] = "65536 * 65536"
        self.reject("integer_range")

    def test_duplicate_json_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"target":"gfx950","target":"gfx942"}')
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                read_plan(path)

    def test_wait_uses_register_dependencies(self):
        source = emit(self.plan)
        self.assertIn('"s_waitcnt lgkmcnt(0)" : "+v"(af), "+v"(bf0)', source)
        self.assertIn('"ds_read_b128 %0, %1" : "=&v"(af)', source)
        self.assertIn('"ds_write_b128 %0, %1"', source)

    def test_emitter_contains_specific_instruction(self):
        source = emit(self.plan)
        self.assertIn("__builtin_amdgcn_mfma_f32_16x16x32_bf16", source)
        self.assertIn("smem[768]", source)
        self.assertIn("__builtin_bit_cast(b8, af)", source)
        self.assertIn("u4 acc_bits0=__builtin_bit_cast(u4, total0)", source)
        self.assertIn("uint32_t bits=acc_bits0[j]", source)
        self.assertNotIn("__builtin_bit_cast(uint32_t, acc[j])", source)
        self.assertNotIn("tl.dot", source)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.baseline = self.root/"trials/0000"
        self.records_dir = self.baseline/"artifacts"
        self.records_dir.mkdir(parents=True)
        self.out = self.root/"trials/0001/artifacts"
        self.dependency = self.root/"dependency.py"
        self.dependency.write_text("original dependency\n")
        self.records = {
            "environment.json": {"contract": "frozen", "image_id": "image", "node": "node", "visible_devices": "0",
                "integration_pythonpath": "sources", "trusted_source_sha256": {"judge.py": "frozen"},
                "allow_tf32": False, "plan_sha256": "baseline-plan"},
            "layout-proof.json": {"lean_root": "lean-root", "lean_binary_sha256": "lean-binary"},
            "primus-integration.json": {"megatron_revision": "revision", "source_sha256": {
                str(self.dependency): hashlib.sha256(self.dependency.read_bytes()).hexdigest()}},
        }
        hashes = {}
        for name, record in self.records.items():
            path = self.records_dir/name
            path.write_text(json.dumps(record))
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.manifest = self.records_dir/"evidence-sha256.json"
        self.manifest.write_text(json.dumps(hashes))
        self.result = {"status": "ok", "eligible": True, "artifacts": [*hashes, str(self.manifest)]}
        self.result_path = self.baseline/"result.json"
        self.result_path.write_text(json.dumps(self.result))
        environment = patch.dict(os.environ, {"EVOX_RUN_ROOT": str(self.root)}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_baseline_bootstrap_and_standalone_do_not_create_records(self):
        self.result_path.unlink()
        check_baseline(self.records_dir, "environment.json", {"contract": "new"})
        self.assertFalse(self.result_path.exists())
        with patch.dict(os.environ, {}, clear=True):
            check_baseline(self.out, "environment.json", {"contract": "standalone"})
        with self.assertRaisesRegex(RuntimeError, "campaign_identity"):
            check_baseline(self.out, "environment.json", {"contract": "new"})
        self.assertFalse(self.result_path.exists())

    def test_matching_trials_and_replay_allow_different_plans(self):
        # A candidate plan may change; the workload and trusted context may not.
        for trial in ("0001", "0002", "replay-best"):
            out = self.root/"trials"/trial/"artifacts"
            check_baseline(out, "environment.json", {"contract": "frozen", "image_id": "image"})
            check_baseline(out, "layout-proof.json", self.records["layout-proof.json"])
            check_baseline(out, "primus-integration.json", {"megatron_revision": "revision"})

    def test_identity_drift_and_missing_fields_are_rejected(self):
        for key in ("contract", "image_id", "node", "visible_devices", "integration_pythonpath", "trusted_source_sha256"):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "changed"):
                check_baseline(self.out, "environment.json", {key: "changed"})
        for key in ("lean_root", "lean_binary_sha256"):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                check_baseline(self.out, "layout-proof.json", {key: "changed"})
        for actual in ({"allow_tf32": 0}, {"missing": None}):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                check_baseline(self.out, "environment.json", actual)

    def test_ineligible_or_corrupt_baseline_is_not_adopted(self):
        for change in ({"status": "error"}, {"eligible": False}, {"eligible": 1}, {"artifacts": {}}):
            self.result_path.write_text(json.dumps({**self.result, **change}))
            with self.assertRaisesRegex(RuntimeError, "campaign_identity"):
                check_baseline(self.out, "environment.json", {})
        self.result_path.write_text("not JSON")
        with self.assertRaisesRegex(RuntimeError, "invalid baseline record"):
            check_baseline(self.out, "environment.json", {})

    def test_artifacts_must_be_unique_contained_and_intact(self):
        env = self.records_dir/"environment.json"
        self.result_path.write_text(json.dumps({**self.result, "artifacts": self.result["artifacts"]+[str(env)]}))
        with self.assertRaisesRegex(RuntimeError, "ambiguous"):
            check_baseline(self.out, "environment.json", {})
        self.result_path.write_text(json.dumps(self.result))
        env.write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            check_baseline(self.out, "environment.json", {})
        env.unlink()
        outside = self.root/"environment.json"
        outside.write_text("{}")
        env.symlink_to(outside)
        with self.assertRaisesRegex(RuntimeError, "external"):
            check_baseline(self.out, "environment.json", {})
        with self.assertRaisesRegex(RuntimeError, "outside this run"):
            check_baseline(self.root/"other/artifacts", "environment.json", {})

    def test_dependency_content_and_resolution_drift_are_rejected(self):
        check_baseline(self.out, "primus-integration.json", {"megatron_revision": "revision"})
        with self.assertRaisesRegex(RuntimeError, "changed"):
            check_baseline(self.out, "primus-integration.json", {"source_sha256": {"other.py": "same-content"}})
        self.dependency.write_text("changed dependency\n")
        with self.assertRaisesRegex(RuntimeError, "dependency changed"):
            check_baseline(self.out, "primus-integration.json", {"megatron_revision": "revision"})

    def test_evaluation_stops_before_compilation_on_identity_drift(self):
        candidate = self.root/"candidate"
        seed = candidate/"tasks/gfx950_gemm/bf16_nt_seed.json"
        seed.parent.mkdir(parents=True)
        seed.write_bytes(SEED.read_bytes())
        with patch("judge.command") as command:
            result = evaluate(candidate, self.out)
        command.assert_not_called()
        self.assertEqual(result["status"], "error")
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["score"])
        self.assertIn("campaign_identity", result["summary"])


if __name__ == "__main__":
    unittest.main()
