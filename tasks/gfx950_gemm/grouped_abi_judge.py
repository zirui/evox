"""Paired, forward-only Primus grouped-linear probe with a HEIR leaf replacement."""
import argparse
import ctypes
from hashlib import sha256
import importlib
from importlib.metadata import version
from itertools import accumulate
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from heir import emit
from judge import digest, ordered_kernels, save
from tile_view_judge import DEEPSEEK_V3_LENGTHS, check_group_owners, group_views

# Same logical shape with a different distribution, not a captured training batch.
SKEW = (0, 31, 1, 0, 641, 63, 0, 511, 17, 0, 255, 2, 64, 4, 0, 459)
YAKK_A43 = (124, 79, 207, 105, 70, 59, 149, 56, 176, 155, 210, 68, 136, 138, 139, 177)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior", type=Path, help="completed tile_view_judge evidence directory")
    cli.add_argument("output", type=Path)
    cli.add_argument("--pci", required=True)
    cli.add_argument("--isa",type=Path,help="load a certified ISA edit of this exact HEIR ELF")
    args = cli.parse_args()
    out = args.output.resolve()
    out.mkdir()
    import torch
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.global_vars import set_args
    from primus.backends.megatron.core.extensions import primus_turbo as primus
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import group_offs_from_lens

    impl = importlib.import_module("primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl")
    ops = primus.primus_turbo_torch.ops
    backend = impl.GroupedGEMMTritonBackend
    original, execute = ops.grouped_gemm, backend.execute
    prior = args.prior.resolve()
    record = json.loads((prior/"result.json").read_text())
    case, = [r for r in record["cases"] if r["case"] == "deepseek_v3_grouped"]
    binding = prior/"deepseek_v3_grouped/binding.json"
    binary = binding.with_name("kernel.hsaco")
    if not record["complete"] or digest(binary) != case["code_object_sha256"] or digest(binding) != case["binding_sha256"]:
        raise RuntimeError("prior grouped ELF or binding lacks provenance")
    certificate = None
    if args.isa:
        from isa_drain import approved_isa
        site = json.loads(Path(__file__).with_name("cake_isa_corpus.json").read_text())["sites"]["grouped"]
        binary,certificate = approved_isa(binary,args.isa,site)
    plan = json.loads(binding.read_text())["plan"]
    rows, n, k = plan["block"][0]//4, 7168, 2048

    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or not props.gcnArchName.startswith("gfx950:") or "MI355X" not in props.name:
        raise RuntimeError("expected one MI355X")
    hip, ptr = ctypes.CDLL("libamdhip64.so.7"), ctypes.c_void_p
    hip.hipModuleLoad.argtypes = [ctypes.POINTER(ptr), ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ptr), ptr, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [ptr]+[ctypes.c_uint]*7+[ptr, ctypes.POINTER(ptr), ptr]
    hip.hipModuleUnload.argtypes = [ptr]
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]

    def hip_ok(status):
        if status:
            raise RuntimeError(f"HIP status {status}")

    pci = ctypes.create_string_buffer(32)
    hip_ok(hip.hipDeviceGetPCIBusId(pci, len(pci), 0))
    if pci.value.decode() != args.pci:
        raise RuntimeError(f"unexpected PCI device {pci.value!r}")
    sources = [Path(mod.__file__) for mod in (primus, impl, importlib.import_module(original.__module__))]
    save(out/"environment.json", {"hip": torch.version.hip, "pci": args.pci, "torch": torch.__version__,
                                  "primus_turbo": version("primus-turbo"), "columns": plan["column_tiles"],
                                  "source_sha256": {str(p): digest(p) for p in sources},
                                  "code_object": str(binary), "code_object_sha256": digest(binary),
                                  "isa_certificate_sha256":certificate,
                                  "binding_sha256": digest(binding), "checker_sha256": digest(Path(__file__))})
    set_args(argparse.Namespace(offload=False, offload_ops=[]))
    config = TransformerConfig(num_layers=1, hidden_size=k, num_attention_heads=1, tensor_model_parallel_size=1,
                               bf16=True, params_dtype=torch.bfloat16, sequence_parallel=False,
                               gradient_accumulation_fusion=False, use_cpu_initialization=False)
    layer = primus.PrimusTurboGroupedLinear(16, k, n, parallel_mode=None, config=config,
                                           init_method=torch.nn.init.zeros_, bias=False, skip_bias_add=False,
                                           is_expert=True, pg_collection=ProcessGroupCollection(expt_tp=None)).eval()
    if torch.distributed.is_initialized():
        raise RuntimeError("expected process-local forward")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(481)
    module, fn = ptr(), ptr()
    hip_ok(hip.hipModuleLoad(ctypes.byref(module), bytes(binary)))
    hip_ok(hip.hipModuleGetFunction(ctypes.byref(fn), module, b"heir_gemm"))

    results = []
    with torch.inference_mode():
        layer.weights.uniform_(-0.125, 0.125)
        weights_before = layer.weights.clone()
        weights_sha = sha256(weights_before.view(torch.uint8).cpu().numpy()).hexdigest()
        for label, lengths in (("empty_expert", DEEPSEEK_V3_LENGTHS), ("skew", SKEW), ("yakk_a43", YAKK_A43)):
            # Only the operator inputs are synthetic. Capture the offsets actually passed to the selected leaf.
            d = out/label
            d.mkdir()
            prefix = list(accumulate(lengths, initial=0))
            x = torch.empty((prefix[-1], k), device="cuda", dtype=torch.bfloat16).uniform_(-0.125, 0.125)
            splits = torch.tensor(lengths, device="cuda", dtype=torch.int64)
            x_before = x.clone()
            want = torch.cat([x[a:b] @ layer.weights[g].T for g, (a,b) in enumerate(zip(prefix, prefix[1:])) if a < b])
            seen = []

            def capture(*pos, **kw):
                seen.append((kw["group_lens"].tolist(), kw["group_offs"].tolist(), kw["trans_a"], kw["trans_b"]))
                return execute(*pos, **kw)

            with patch.object(backend, "execute", staticmethod(capture)):
                reference, ref_bias = layer(x, splits)
            if ref_bias is not None or seen != [(list(lengths), prefix, False, True)]:
                raise RuntimeError(f"expected one native Triton BF16 NT leaf with these offsets, got {seen}")
            torch.testing.assert_close(reference, want, atol=1e-2, rtol=1e-2)
            views, starts = group_views(lengths, rows, n)
            m = rows*len(views)
            plan["grid"][1] = len(views)
            buffers = {"A": {"shape": [m,k], "access": "read"}, "W": {"shape": [16*n,k], "access": "read"},
                       "C": {"shape": [m,n], "access": "write"}}
            check_group_owners(views, starts, lengths, rows, n)
            if emit(plan, (m,n,k), buffers, tile_views=views) != binding.with_name("kernel.hip.cpp").read_text():
                raise RuntimeError("new layout does not match the archived compiled program")
            save(d/"abi.json", {"reference_offsets": seen[0][1], "reference_leaf": backend.__name__, "lengths": lengths,
                                "logical_shape": list(x.shape), "packed_rows": m, "grid": plan["grid"], "table": views,
                                "weight_sha256": weights_sha, "input_sha256": sha256(x_before.view(torch.uint8).cpu().numpy()).hexdigest()})
            phases = []
            profile_stages = False
            hits = [0]

            def candidate(a, w, group_lens, *, trans_b):
                if (not trans_b or a is not x or w is not layer.weights or group_lens is not splits):
                    raise RuntimeError("unexpected Primus grouped forward ABI")
                hits[0] += 1
                ts = [perf_counter()]
                current = tuple(group_lens.tolist())
                offsets = group_offs_from_lens(group_lens).tolist()
                if current != lengths or offsets != prefix:
                    raise RuntimeError("lengths/offsets have changed since the checked binding")
                table, packed_starts = group_views(current, rows, n)
                if table != views:
                    raise RuntimeError("upload must match the checked table")
                table_arg = torch.tensor(table, device=a.device, dtype=torch.int32)
                if profile_stages:
                    torch.cuda.synchronize(); ts.append(perf_counter())
                packed = a.new_zeros((m,k))
                for i, length in enumerate(current):
                    if length:
                        start = packed_starts[i]
                        packed[start:start+length].copy_(a[offsets[i]:offsets[i+1]])
                if profile_stages:
                    torch.cuda.synchronize(); ts.append(perf_counter())
                c = a.new_empty((m,n))
                pointers = (ptr*4)(packed.data_ptr(), w.data_ptr(), c.data_ptr(), table_arg.data_ptr())
                argv = (ptr*4)(*(ctypes.addressof(pointers)+i*ctypes.sizeof(ptr) for i in range(4)))
                hip_ok(hip.hipModuleLaunchKernel(fn,*plan["grid"],*plan["block"],0,
                        ptr(torch.cuda.current_stream().cuda_stream),argv,None))
                if profile_stages:
                    torch.cuda.synchronize(); ts.append(perf_counter())
                logical = torch.cat([c[s:s+length] for s,length in zip(packed_starts,current) if length])
                if profile_stages:
                    torch.cuda.synchronize(); ts.append(perf_counter())
                    phases.append([1e3*(b-a) for a,b in zip(ts,ts[1:])])
                return logical

            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as ref_prof:
                layer(x,splits)
                torch.cuda.synchronize()
            with patch.object(ops, "grouped_gemm", candidate), torch.profiler.profile(activities=activities) as cand_prof:
                actual, bias = layer(x,splits)
                torch.cuda.synchronize()
            if bias is not None or hits[0] != 1 or actual.shape != want.shape or ops.grouped_gemm is not original:
                raise RuntimeError("candidate seam count, restoration or output ABI")
            torch.testing.assert_close(actual, want, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(actual, reference, atol=1e-2, rtol=1e-2)
            kernels, device_us = {}, {}
            for arm, prof, required in (("reference",ref_prof,"grouped_bf16_persistent_gemm"),
                                        ("candidate",cand_prof,"heir_gemm")):
                trace = d/(arm+".json")
                prof.export_chrome_trace(str(trace))
                events = ordered_kernels(json.loads(trace.read_text())["traceEvents"])
                compute = [e["dur"] for e in events if required in e["name"]]
                if len(compute) != 1:
                    raise RuntimeError(f"missing or duplicate {arm} compute dispatch")
                kernels[arm], device_us[arm] = [e["name"] for e in events], compute[0]
            samples = {"reference": [], "candidate": []}
            for rep in range(13):
                arms = (("reference", original), ("candidate", candidate))
                for arm, fn_at_seam in (arms if rep % 2 == 0 else reversed(arms)):
                    with patch.object(ops, "grouped_gemm", fn_at_seam):
                        t0 = perf_counter()
                        layer(x,splits)
                        torch.cuda.synchronize()
                        if rep >= 3:
                            samples[arm].append(1e3*(perf_counter()-t0))
            profile_stages = True
            with patch.object(ops, "grouped_gemm", candidate):
                for _ in range(10):
                    layer(x,splits)
            save(d/"timing.json", {"paired_wall_ms": samples, "staged_serialized_ms": phases,
                                  "stage_order": ["table", "pack", "kernel", "unpack"]})
            if (not torch.equal(x.view(torch.int16), x_before.view(torch.int16))
                    or not torch.equal(layer.weights.view(torch.int16), weights_before.view(torch.int16))
                    or splits.tolist() != list(lengths)):
                raise RuntimeError("forward modified input, weights or split tensor")
            results.append({"case": label, "kernels": kernels, "profile_compute_us": device_us,
                            "wall_median_ms": {a: median(v) for a,v in samples.items()},
                            "staged_median_ms": dict(zip(("table","pack","kernel","unpack"), map(median, zip(*phases)))),
                            "max_abs_vs_independent": (actual.float()-want.float()).abs().max().item()})
    hip_ok(hip.hipModuleUnload(module))
    save(out/"result.json", {"cases": results, "machine_verified": False, "eligible": False})


if __name__ == "__main__":
    main()
