import ast
import copy
import hashlib
import importlib
import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from heir import check, emit, expression, read_plan
from judge import audit_axioms, check_baseline, compare_output, evaluate, missing_isa_features, ordered_kernels

SEED = Path(__file__).with_name("reference_plan.json")
COPY = {"schema_version": 6, "contract": "bf16_copy_128_512_v1", "target": "gfx950", "wave_size": 64,
        "block": [128,1,1], "grid": [1,4,1], "loop": {"iterations": 16, "body": [
            {"id": "gx", "op": "load", "buffer": "X", "result": "v", "row": "t // 4", "k": "8 * (t % 4)", "waves": [0,1]},
            {"id": "wait", "op": "wait", "counter": "vmem"},
            {"id": "gy", "op": "global_store", "buffer": "Y", "value": "v", "row": "t // 4", "k": "8 * (t % 4)", "waves": [0,1]}]}}
COPY_BUFFERS = {"X": {"shape": [128,512], "access": "read"}, "Y": {"shape": [128,512], "access": "write"}}


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = read_plan(SEED)
        self.ops = {item["id"]: item for item in self.plan["loop"]["body"]}
        self.shape = (128, 512, 512)

    def reject(self, code):
        with self.assertRaisesRegex(ValueError, code):
            check(self.plan, self.shape)

    def remove(self, operation_id):
        self.plan["loop"]["body"].remove(self.ops[operation_id])

    def geometry(self, waves, shape=None, columns=1, partitions=2):
        self.shape = shape or self.shape
        m, n, k = self.shape
        self.plan.update(block=[64*waves, 1, 1], grid=[n//(16*columns), m//(16*waves), 1], column_tiles=columns)
        self.plan["lds"] = {"A": {"base": 0, "bytes": 1024*waves}, "B": {"base": 1024*waves, "bytes": 1024*columns}}
        self.plan["loop"].update(iterations=k//32, partitions=partitions)
        self.ops["ga"]["waves"] = self.ops["sa"]["waves"] = list(range(waves))
        self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = [0]

    def test_wave_geometries(self):
        for waves, shape, columns, producer in ((1, (128,512,512), 1, 0), (4, (128,512,512), 1, 0),
                (4, (64,64,64), 1, 0), (4, (8192,576,7168), 4, 0), (4, (128,512,512), 1, 3)):
            with self.subTest(waves=waves, shape=shape, columns=columns, producer=producer):
                self.geometry(waves, shape, columns)
                self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = [producer]
                checked = check(self.plan, shape)
                self.assertEqual(checked["threads_enumerated"], 64*waves)
                self.assertEqual(checked["output_owners_per_block"], 256*waves*columns)
                self.assertEqual(checked["lds_bytes"], 1024*(waves+columns))
                source = emit(self.plan, shape)
                self.assertIn(f"__launch_bounds__({64*waves})", source)
                self.assertIn(f"m0=blockIdx.y*{16*waves}u", source)
                if waves > 1:
                    self.assertEqual(source.count(f"if (w == {producer})"), 2*columns)

    def test_explicit_views_share_dense_schedule(self):
        self.geometry(2, (64, 32, 64), columns=2)
        dense = emit(self.plan, self.shape)
        viewed = emit(self.plan, self.shape, tile_views=[(32,0), (0,0)])
        self.assertNotIn("const uint32_t* views", dense)
        self.assertIn("m0=views[2u*blockIdx.y], w0=views[2u*blockIdx.y+1u]", viewed)
        self.assertEqual(viewed.count("(w0 + n0 +"), 2)
        self.assertEqual(viewed.split("// Independent single-instruction litmus")[1],
                         dense.split("// Independent single-instruction litmus")[1])

    def test_four_waves_share_b_with_tile_views(self):
        self.geometry(4, (128,64,64), columns=4)
        views = [(64,0), (0,0)]
        self.assertEqual(check(self.plan, self.shape, tile_views=views)["lds_bytes"], 8192)
        self.assertEqual(emit(self.plan, self.shape, tile_views=views).count("if (w == 0)"), 8)
        self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = [0,2]
        with self.assertRaisesRegex(ValueError, "producer_collision"):
            check(self.plan, self.shape, tile_views=views)

    def test_tile_views_bounds_and_coverage(self):
        self.geometry(2, (64,32,64))
        bindings = {"A": {"shape": [64,64], "access": "read"},
                    "W": {"shape": [96,64], "access": "read"},
                    "C": {"shape": [64,32], "access": "write"}}
        views = [(0,0), (32,64)]
        check(self.plan, self.shape, bindings, tile_views=views)
        # The task, not the compiler, owns logical expert identity.
        check(self.plan, self.shape, bindings, tile_views=[(0,0), (32,32)])
        for invalid in ([], [(0,0)], [(0,0),(0,64)], [(0,0),(31,64)], [(0,0),(32,65)],
                        [(0,0),(32,-1)], [(False,0),(32,64)], [(0,0),(32,64,1)]):
            with self.subTest(views=invalid), self.assertRaisesRegex(ValueError, "tile_views"):
                emit(self.plan, self.shape, bindings, tile_views=invalid)
        with self.assertRaisesRegex(ValueError, "tile_views: MFMA only"):
            emit(COPY, (128,512), COPY_BUFFERS, tile_views=views)

    def test_unsupported_wave_count(self):
        for waves in (3, 8):
            self.plan["block"] = [64*waves, 1, 1]
            self.reject("unsupported_wave_count")

    def test_m_divisibility_depends_on_geometry(self):
        shape = (32,16,32)
        for waves in (1, 2):
            self.geometry(waves, shape, partitions=1)
            check(self.plan, shape)
            emit(self.plan, shape)
        self.geometry(4, shape, partitions=1)
        self.reject("unsupported_kernel_shape")
        with self.assertRaisesRegex(ValueError, "unsupported_kernel_shape"):
            emit(self.plan, shape)

    def test_inconsistent_block_geometry(self):
        self.plan["block"] = [256, 1, 1]
        self.reject("unsupported_contract: grid")
        for block in ([65,1,1], [0,1,1], [True,1,1], [128,2,1], [128,1], "128"):
            self.plan["block"] = block
            self.reject("unsupported_block")

    def test_participation_is_bounded_by_wave_count(self):
        self.geometry(4)
        self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = [4]
        self.reject("participation")

    def test_colliding_b_producers_four_waves(self):
        self.geometry(4)
        self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = [1, 3]
        self.reject("producer_collision")

    def test_missing_a_producer_wave(self):
        self.geometry(4)
        self.ops["ga"]["waves"] = self.ops["sa"]["waves"] = [0, 1, 2]
        self.reject("publication_not_established")

    def test_four_wave_storage_extent_and_budget(self):
        self.geometry(4, (8192,576,7168), columns=4)
        self.plan["lds"]["A"]["bytes"] = 2048
        self.reject("lds_layout")
        self.plan["lds"]["A"]["bytes"] = 4096
        self.plan["lds"]["B"]["base"] += 16
        self.reject("lds_overlap_or_budget")

    def test_emitter_renders_nonempty_wave_subsets(self):
        self.geometry(4)
        checked = check(self.plan, self.shape)
        # Isolate rendering; incomplete A participation still fails admission.
        for mask in range(1, 15):
            subset = [w for w in range(4) if mask & (1 << w)]
            self.ops["ga"]["waves"] = self.ops["sa"]["waves"] = subset
            self.reject("publication_not_established")
            with patch("heir.check", return_value=checked):
                source = emit(self.plan, self.shape)
            self.assertIn("if (" + " || ".join(f"w == {w}" for w in subset) + ") av", source)

    def test_isa_smoke_features_follow_operations_and_geometry(self):
        base = [self.plan["mfma"]["opcode"], "s_waitcnt", "ds_read", "ds_write"]
        for waves in (1, 2, 4):
            self.geometry(waves)
            self.assertEqual(missing_isa_features(self.plan, " ".join(base)), [] if waves == 1 else ["s_barrier"])
            complete = " ".join(base + ["s_barrier"])
            self.assertEqual(missing_isa_features(self.plan, complete), [])
            for word in base:
                self.assertEqual(missing_isa_features(self.plan, complete.replace(word, "")), [word])
        for op, word in (("wait", "s_waitcnt"), ("read", "ds_read"), ("store", "ds_write"), ("mfma", base[0])):
            plan = {"block": [64, 1, 1], "wave_size": 64, "loop": {"body": [{"op": op}]}}
            self.assertEqual(missing_isa_features(plan, ""), [word])
        plan["loop"]["body"] = [{"op": "load"}, {"op": "wait"}]
        self.assertEqual(missing_isa_features(plan, "s_waitcnt"), [])

    def test_ir_barriers_remain_required_at_every_wave_count(self):
        body = self.plan["loop"]["body"][:]
        for waves in (1, 2, 4):
            self.geometry(waves)
            for event, error in (("publish", "publication_not_established"), ("retire", "loop_end_obligation")):
                self.plan["loop"]["body"] = [item for item in body if item["id"] != event]
                self.reject(error)
            self.plan["loop"]["body"] = body

    def test_copy_uses_shared_load_and_two_buffer_abi(self):
        result = check(COPY, (128,512), COPY_BUFFERS)
        self.assertEqual(result["lds_bytes"], 0)
        self.assertEqual(result["global_stores"], [{"destination": "Y", "source": "X", "elements": 65536, "same_index": True, "first_mismatch": None}])
        source = emit(COPY, (128,512), COPY_BUFFERS)
        self.assertIn("void heir_gemm(const uint16_t* X, uint16_t* Y)", source)
        self.assertIn("*reinterpret_cast<const u4*>(X +", source)
        self.assertIn("*reinterpret_cast<u4*>(Y +", source)
        for unwanted in ("smem", "acc0", "heir_mfma", "__syncthreads", "__builtin_amdgcn_mfma"):
            self.assertNotIn(unwanted, source)

    def test_copy_memory_rejections(self):
        for code, field, value in (("undefined_value", "value", "missing"), ("global_access_interval", "row", "32"),
                                   ("producer_collision", "row", "0"), ("output_coverage", "waves", [0])):
            plan = copy.deepcopy(COPY)
            plan["loop"]["body"][-1][field] = value
            if code == "producer_collision":
                plan["loop"]["body"][-1]["k"] = "0"
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, code):
                check(plan, (128,512), COPY_BUFFERS)
        plan = copy.deepcopy(COPY)
        del plan["loop"]["body"][1]
        with self.assertRaisesRegex(ValueError, "completion_not_established"):
            check(plan, (128,512), COPY_BUFFERS)

    def test_shifted_source_is_reported_not_assumed_identity(self):
        plan = copy.deepcopy(COPY)
        plan["loop"]["body"][0]["k"] = "8 * ((t + 1) % 4)"
        effect = check(plan, (128,512), COPY_BUFFERS)["global_stores"][0]
        self.assertFalse(effect["same_index"])
        self.assertEqual(effect["first_mismatch"], [0, "X", 8])
        plan["loop"]["body"][0]["buffer"] = "A"
        plan["loop"]["body"][-1]["buffer"] = "C"
        self.assertEqual(check(plan, (128,512,512))["global_stores"][0]["source"], "A")

    def test_copy_has_no_unused_sections_or_input_writes(self):
        for field in ("lds", "mfma", "operand", "accumulator", "output", "column_tiles"):
            plan = {**copy.deepcopy(COPY), field: {}}
            with self.assertRaisesRegex(ValueError, "schema"):
                check(plan, (128,512), COPY_BUFFERS)
        plan = copy.deepcopy(COPY)
        plan["loop"]["body"][-1]["buffer"] = "X"
        with self.assertRaisesRegex(ValueError, "buffer_access"):
            check(plan, (128,512), COPY_BUFFERS)
        self.assertEqual(missing_isa_features(COPY, "global_store s_waitcnt"), [])
        self.assertEqual(missing_isa_features(COPY, "s_waitcnt"), ["global_store"])

    def test_copy_comparison_preserves_every_bf16_bit_pattern(self):
        import torch
        reference = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        compare_output(torch, reference.clone(), reference, "copy")
        for index, value in ((0, -32768), (0x7fc1, 0x7fc2)):
            actual = reference.clone()
            actual.view(torch.int16)[index] = value
            with self.assertRaisesRegex(AssertionError, "copy output bits differ"):
                compare_output(torch, actual, reference, "copy")

    def test_transfer_events_are_opt_in_and_keep_metadata_checks(self):
        events = [{"cat": "kernel", "ph": "X", "name": "heir", "ts": 2, "dur": 1},
                  {"cat": "gpu_memcpy", "ph": "X", "name": "DtoD", "ts": 1, "dur": 1}]
        self.assertEqual([x["name"] for x in ordered_kernels(events)], ["heir"])
        self.assertEqual([x["name"] for x in ordered_kernels(events, ("kernel", "gpu_memcpy"))], ["DtoD", "heir"])
        events[1]["dur"] = 0
        with self.assertRaisesRegex(RuntimeError, "invalid GPU kernel event"):
            ordered_kernels(events, ("kernel", "gpu_memcpy"))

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

    def test_module_imports_are_guarded(self):
        tree = ast.parse(SEED.with_name("judge.py").read_text())
        guard = next(node for node in ast.walk(tree)
                     if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "module_gates"
                     and any(isinstance(x, ast.Constant) and x.value == "primus_turbo.pytorch.modules.linear" for x in ast.walk(node)))
        guarded_imports = {x.args[0].value for x in ast.walk(guard) if isinstance(x, ast.Call)
                           and isinstance(x.func, ast.Attribute) and x.func.attr == "import_module"}
        self.assertIn("primus.backends.megatron.core.extensions.primus_turbo", guarded_imports)
        self.assertEqual(sum(name.startswith("megatron.") for name in guarded_imports), 3)
        code = compile(ast.Module(body=[guard], type_ignores=[]), "module-guard", "exec")
        namespace = {"module_gates": False, "importlib": importlib, "result": {"metrics": {"module_gates_ran": False}}}
        with patch.object(importlib, "import_module", side_effect=RuntimeError("module import reached")) as importer:
            exec(code, namespace)
            importer.assert_not_called()
            self.assertFalse(namespace["result"]["metrics"]["module_gates_ran"])
            namespace["module_gates"] = True
            with self.assertRaisesRegex(RuntimeError, "module import reached"):
                exec(code, namespace)
            importer.assert_called_once_with("primus_turbo.pytorch.modules.linear")
            self.assertTrue(namespace["result"]["metrics"]["module_gates_ran"])

    def test_seed(self):
        result = check(self.plan, self.shape)
        self.assertEqual(result["lds_bytes"], 3072)
        self.assertEqual(result["output_owners_per_block"], 512)
        self.assertEqual(result["formal_proof"], "not_implemented")

    def test_safe_reorder(self):
        body = self.plan["loop"]["body"]
        body[3], body[4] = body[4], body[3]
        check(self.plan, self.shape)
        source = emit(self.plan, self.shape)
        self.assertLess(source.index("// HEIR sb"), source.index("// HEIR sa"))

    def test_rotated_storage_preserves_provenance(self):
        self.ops["sa"]["offset"] = "16*((t+1)%128)"
        self.ops["ra"]["offset"] = "16*((4*(16*w+l%16)+l//16+1)%128)"
        check(self.plan, self.shape)
        self.assertIn("% 128u", emit(self.plan, self.shape))

    def test_rotating_only_writer_breaks_provenance(self):
        self.ops["sa"]["offset"] = "16*((t+1)%128)"
        self.reject("fragment_map_mismatch")

    def test_both_waves_must_read_correct_b_provenance(self):
        self.ops["rb"]["offset"] = "16*((4*(l%16)+l//16+w)%64)"
        self.reject("fragment_map_mismatch")

    def test_wave1_produces_b(self):
        self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = [1]
        check(self.plan, self.shape)
        source = emit(self.plan, self.shape)
        self.assertEqual(source.count("if (w == 1)"), 2)
        self.assertNotIn("if (w == 0)", source)

    def test_colliding_b_producers(self):
        self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = [0, 1]
        self.reject("producer_collision")

    def test_missing_b_producer(self):
        self.ops["gb"]["waves"] = self.ops["sb"]["waves"] = []
        self.reject("publication_not_established")

    def test_undefined_or_forward_value(self):
        for name in ("missing", "af"):
            self.ops["sa"]["value"] = name
            self.reject("undefined_value")

    def test_undefined_slot(self):
        self.ops["ra"]["slot"] = "missing"
        self.reject("undefined_slot")

    def test_participation_requires_matching_load(self):
        self.ops["sb"]["waves"] = [1]
        self.reject("operand_binding")

    def test_invalid_participation(self):
        for waves in ([True], [2], [0, 0], [1, 0], "0"):
            self.ops["gb"]["waves"] = waves
            self.reject("participation")

    def test_value_names_are_explicit_links(self):
        source = emit(self.plan, self.shape)
        for item in self.ops.values():
            for field in ("value", "result", "a", "b"):
                if field in item:
                    item[field] = "renamed_" + item[field]
        self.assertEqual(emit(self.plan, self.shape), source)
        self.ops["mma"]["a"] = self.ops["mma"]["b"]
        self.reject("operand_binding")

    def test_accumulator_operand_is_explicit(self):
        self.ops["mma"]["c"] = "missing"
        self.reject("undefined_value")
        self.ops["mma"]["c"] = "af"
        self.reject("operand_binding")

    def test_old_schemas_are_rejected(self):
        for version in (4, 5):
            self.plan["schema_version"] = version
            self.reject("unsupported_contract: schema_version")

    def test_legacy_maps_are_rejected(self):
        self.plan["maps"] = {}
        self.reject("schema")

    def test_wait_counter_is_explicit(self):
        self.ops["wv"]["counter"] = "lds"
        self.reject("completion_not_established")
        self.ops["wv"]["counter"] = "vmem_3"
        self.reject("unsupported_counter")

    def test_relocated_b_slot(self):
        self.plan["lds"]["B"]["base"] = 2064
        self.assertEqual(check(self.plan, self.shape)["lds_bytes"], 3088)
        self.assertIn("2064u", emit(self.plan, self.shape))

    def test_column_tiles(self):
        for columns in (1, 2, 4):
            with self.subTest(columns=columns):
                self.plan["column_tiles"] = columns
                self.plan["grid"][0] = 32//columns
                self.plan["lds"]["B"]["bytes"] = 1024*columns
                result = check(self.plan, self.shape)
                self.assertEqual(result["output_owners_per_block"], 512*columns)
                self.assertEqual(result["lds_bytes"], 2048+1024*columns)
                source = emit(self.plan, self.shape)
                self.assertEqual(source.count("__builtin_amdgcn_mfma_f32_16x16x32_bf16"), columns+1)
                self.assertIn(f"acc_bits{columns-1}[j]", source)
        self.ops["rb"]["offset"] = "1024"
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
        self.shape = (8192, 576, 7168)
        self.assertEqual(check(self.plan, self.shape)["shape"], list(self.shape))
        source = emit(self.plan, self.shape)
        self.assertIn("q<(part+1u)*112u", source)
        self.assertIn("*7168u", source)
        self.assertIn("*576u", source)
        self.plan["loop"]["read_generation"] = "q % 16"
        self.reject("stale_generation")

    def test_partition_contract(self):
        for parts in (1, 2, 4):
            self.plan["loop"]["partitions"] = parts
            self.assertEqual(check(self.plan, self.shape)["partitions"], parts)
            source = emit(self.plan, self.shape)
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
        binding = tomllib.loads(SEED.with_name("task.toml").read_text())["contracts"][self.plan["contract"]]
        self.shape = tuple(binding[1])
        checked = check(self.plan, self.shape)
        self.assertEqual(checked["shape"], [8192, 576, 7168])
        self.assertEqual(binding[0], [8191, 575, 7167])
        source = emit(self.plan, self.shape)
        self.assertIn("*7168u", source)
        self.assertIn("*576u", source)
        self.plan["grid"] = [8, 255, 1]
        self.reject("unsupported_contract")

    def test_holdout_binding(self):
        self.plan["contract"] = "bf16_nt_4096_6144_4096_holdout_v1"
        self.plan["grid"] = [384, 128, 1]
        self.plan["loop"]["iterations"] = 128
        self.shape = (4096, 6144, 4096)
        self.assertEqual(check(self.plan, self.shape)["shape"], list(self.shape))
        self.plan["column_tiles"] = 4
        self.plan["grid"][0] = 96
        self.plan["lds"]["B"]["bytes"] = 4096
        self.assertEqual(check(self.plan, self.shape)["output_owners_per_block"], 2048)

    def test_projection_requires_matching_bindings(self):
        self.plan["contract"] = "bf16_nt_8192_576_7168_v1"
        self.shape = (8192, 576, 7168)
        self.reject("unsupported_contract")
        self.plan["grid"] = [36, 256, 1]
        self.reject("loop_carry")

    def test_unaligned_shape(self):
        self.shape = (129, 576, 7167)
        self.reject("unsupported_kernel_shape")

    def test_unseen_shapes_and_opaque_task_names(self):
        for shape in ((32,16,32), (64,64,64), (256,768,1024)):
            m, n, k = shape
            plan = copy.deepcopy(self.plan)
            plan.update(contract="operator-owned-name", grid=[n//16,m//32,1])
            plan["loop"].update(iterations=k//32, partitions=1)
            self.assertEqual(check(plan, shape)["shape"], list(shape))
            source = emit(plan, shape)
            plan["contract"] = "another-opaque-name"
            self.assertEqual(source, emit(plan, shape))

    def test_shape_validation_is_not_case_membership(self):
        for shape in ((0,512,512), (32,0,32), (32,16,0), (33,16,32), (32,17,32),
                      (32,16,33), (True,512,512), (32.0,16,32), (32,16)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "unsupported_kernel_shape"):
                check(self.plan, shape)
        with self.assertRaisesRegex(ValueError, "integer_range"):
            check(self.plan, (2**32,512,512))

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
        self.ops["rb"]["offset"] = "2048 + 2 * ((l % 16) * 32 + 8 * (l // 16))"
        self.reject("lds_access_interval")

    def test_global_vector_end(self):
        self.ops["ga"]["k"] = "32"
        self.reject("global_access_interval")

    def test_lds_alignment(self):
        self.ops["sa"]["offset"] = "2"
        self.reject("lds_access_interval")

    def test_missing_vmem_wait(self):
        self.remove("wv")
        self.reject("completion_not_established")

    def test_missing_store_wait(self):
        self.remove("ws")
        self.reject("publication_not_established")

    def test_missing_read_wait(self):
        self.remove("wr")
        self.reject("completion_not_established")

    def test_missing_publication(self):
        self.remove("publish")
        self.reject("publication_not_established")

    def test_missing_retirement(self):
        self.remove("retire")
        self.reject("loop_end_obligation")

    def test_stale_generation(self):
        self.plan["loop"]["read_generation"] = "0"
        self.reject("stale_generation")

    def test_producer_is_not_fragment(self):
        self.ops["ra"]["offset"] = self.ops["sa"]["offset"]
        self.reject("fragment_map_mismatch")

    def test_duplicate_producer(self):
        self.ops["sa"]["offset"] = "0"
        self.reject("producer_collision")

    def test_output_owner_is_not_a_plan_choice(self):
        self.plan["output"]["c_row"] = "0"
        self.reject("unsupported_contract: output")

    def test_loop_carry(self):
        self.plan["loop"]["carry"] = "zero"
        self.reject("loop_carry")

    def test_partial_wait_and_divergent_barrier_are_unsupported(self):
        for op in ("wait_vmem_3", "barrier_wave0", "raw_asm"):
            with self.subTest(op=op):
                plan = copy.deepcopy(self.plan)
                plan["loop"]["body"][2]["op"] = op
                with self.assertRaisesRegex(ValueError, "unsupported_operation"):
                    check(plan, self.shape)

    def test_expression_language(self):
        for text in ("__import__('os')", "t.__class__", "[t][0]", "t / 4", "t // 0", "2 ** 32", "True", "-1", "t << 1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                expression(text)

    def test_integer_overflow(self):
        self.ops["ga"]["k"] = "65536 * 65536"
        self.reject("integer_range")

    def test_duplicate_json_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"target":"gfx950","target":"gfx942"}')
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                read_plan(path)

    def test_wait_uses_register_dependencies(self):
        source = emit(self.plan, self.shape)
        self.assertIn('"s_waitcnt lgkmcnt(0)" : "+v"(af), "+v"(bf0)', source)
        self.assertIn('"ds_read_b128 %0, %1" : "=&v"(af)', source)
        self.assertIn('"ds_write_b128 %0, %1"', source)

    def test_emitter_contains_specific_instruction(self):
        source = emit(self.plan, self.shape)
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
                "allow_tf32": False, "plan_sha256": "baseline-plan", "module_gates": False},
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
        for key in ("contract", "image_id", "node", "visible_devices", "integration_pythonpath", "trusted_source_sha256", "module_gates"):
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

    def test_copy_contract_semantics_precede_unit_tests(self):
        candidate = self.root/"candidate"
        seed = candidate/"tasks/gfx950_gemm/bf16_nt_seed.json"
        seed.parent.mkdir(parents=True)
        shifted = copy.deepcopy(COPY)
        shifted["loop"]["body"][0]["k"] = "8 * ((t + 1) % 4)"
        gemm = read_plan(SEED)
        gemm["contract"] = COPY["contract"]
        forwarding = copy.deepcopy(COPY)
        forwarding["contract"] = "bf16_nt_128_512_512_v0"
        forwarding["loop"]["body"][0]["buffer"] = "A"
        forwarding["loop"]["body"][-1]["buffer"] = "C"
        for label, plan, code, switch in (("shift", shifted, "provenance mismatch", "0"),
                ("gemm", gemm, "operation form mismatch", "0"), ("forward", forwarding, "operation form mismatch", "0"),
                ("modules", COPY, "module gates not applicable", "1")):
            seed.write_text(json.dumps(plan))
            with patch.dict(os.environ, {"HEIR_CONTRACT": plan["contract"], "HEIR_MODULE_GATES": switch}, clear=True), patch("judge.command") as command:
                result = evaluate(candidate, self.out/label)
            command.assert_not_called()
            self.assertEqual(result["status"], "invalid")
            self.assertEqual(result["checks"], [])
            self.assertIn(code, result["summary"])
        seed.write_text(json.dumps(COPY))
        with patch.dict(os.environ, {"HEIR_CONTRACT": COPY["contract"]}, clear=True), \
                patch("judge.command", side_effect=RuntimeError("stop after static")), patch("judge.importlib.import_module") as imports:
            result = evaluate(candidate, self.out/"positive")
        imports.assert_not_called()
        self.assertEqual(len(result["checks"]), 1)
        self.assertEqual(len(result["metrics"]["not_applicable"]), 3)
        self.assertFalse(result["metrics"]["module_gates_ran"])

    def test_module_gate_mode_and_baseline_records(self):
        candidate = self.root/"candidate"
        seed = candidate/"tasks/gfx950_gemm/bf16_nt_seed.json"
        seed.parent.mkdir(parents=True)
        seed.write_bytes(SEED.read_bytes())
        for label, environment, enabled in (("default", {}, False), ("off", {"HEIR_MODULE_GATES": "0"}, False),
                                            ("on", {"HEIR_MODULE_GATES": "1"}, True)):
            with patch.dict(os.environ, environment, clear=True), patch("judge.check_baseline") as baseline, \
                    patch("judge.check", side_effect=ValueError("stop before unit tests")):
                result = evaluate(candidate, self.out/label)
            self.assertEqual(result["summary"], "stop before unit tests")
            self.assertIs(baseline.call_args_list[0].args[2]["module_gates"], enabled)
            self.assertEqual([call.args[1] for call in baseline.call_args_list],
                             ["environment.json"] + (["primus-integration.json"] if enabled else []))
            self.assertFalse(result["metrics"]["module_gates_ran"])
        with patch.dict(os.environ, {"HEIR_MODULE_GATES": "yes"}, clear=True), patch("judge.check_baseline") as baseline:
            result = evaluate(candidate, self.out/"invalid")
        baseline.assert_not_called()
        self.assertEqual(result["status"], "invalid")
        self.assertIn("HEIR_MODULE_GATES must be 0 or 1", result["summary"])

    def test_candidate_cannot_change_the_logical_task(self):
        candidate = self.root/"candidate"
        seed = candidate/"tasks/gfx950_gemm/bf16_nt_seed.json"
        seed.parent.mkdir(parents=True)
        plan = read_plan(SEED)
        plan["contract"] = "not-the-operator-task"
        seed.write_text(json.dumps(plan))
        with patch.dict(os.environ, {}, clear=True), patch("judge.command") as command:
            result = evaluate(candidate, self.out)
        command.assert_not_called()
        self.assertEqual(result["status"], "invalid")
        self.assertIn("cannot choose the evaluation workload", result["summary"])

    def test_physical_shape_binding_precedes_compilation(self):
        candidate = self.root/"candidate"
        seed = candidate/"tasks/gfx950_gemm/bf16_nt_seed.json"
        seed.parent.mkdir(parents=True)
        plan = read_plan(SEED)
        plan["grid"][0] = 1
        seed.write_text(json.dumps(plan))
        with patch.dict(os.environ, {}, clear=True), patch("judge.command") as command:
            result = evaluate(candidate, self.out)
        command.assert_not_called()
        self.assertEqual(result["status"], "invalid")
        self.assertIn("unsupported_contract: grid", result["summary"])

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
