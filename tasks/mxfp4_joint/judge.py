from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

BASE = "84e0457157bd077561cb34e3cb526aeaa28635f2"
FILES = {
    "primus_turbo.flydsl.quantization.mxfp4_quant_kernel": "primus_turbo/flydsl/quantization/mxfp4_quant_kernel.py",
    "primus_turbo.flydsl.gemm.gemm_mxfp4_kernel": "primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py",
    "primus_turbo.pytorch.kernels.quantization.quantization_impl":
        "primus_turbo/pytorch/kernels/quantization/quantization_impl.py",
    "primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl": "primus_turbo/pytorch/kernels/gemm/gemm_fp4_impl.py",
    "primus_turbo.pytorch.ops.quantization": "primus_turbo/pytorch/ops/quantization.py",
    "primus_turbo.pytorch.ops.gemm_fp4": "primus_turbo/pytorch/ops/gemm_fp4.py",
}
# name, M, N, K, Pareto-B weight, A role, B role
SHAPES = [
    ("single-up forward (MXFP8 in Pareto-B)", 16384, 21504, 3072, 0, "input", "weight"),
    ("P0 single-up wgrad", 21504, 3072, 16384, 38, "gradient", "input"),
    ("P0 single-up dgrad", 16384, 3072, 21504, 38, "gradient", "weight"),
    ("P0 single-down dgrad", 16384, 15360, 3072, 38, "gradient", "weight"),
    ("P0 single-down wgrad", 3072, 15360, 16384, 38, "gradient", "input"),
    ("P0 single-down forward", 16384, 3072, 15360, 38, "input", "weight"),
    ("P1 double MLP-down / MLP-up dgrad", 8192, 3072, 12288, 0, "gradient", "weight"),
    ("P1 double MLP-up / MLP-down dgrad", 8192, 12288, 3072, 0, "gradient", "weight"),
    ("P1 double QKV forward", 8192, 9216, 3072, 0, "input", "weight"),
    ("P1 double MLP-up wgrad", 12288, 3072, 8192, 0, "gradient", "input"),
    ("P1 double MLP-down wgrad", 3072, 12288, 8192, 0, "gradient", "input"),
    ("P2 double QKV dgrad", 8192, 3072, 9216, 0, "gradient", "weight"),
    ("P2 double QKV wgrad", 9216, 3072, 8192, 0, "gradient", "input"),
    ("P2 attention projection forward / dgrad", 8192, 3072, 3072, 0, "input", "weight"),
    ("P2 attention projection wgrad", 3072, 3072, 8192, 0, "gradient", "input"),
]
assert len(SHAPES) == len({x[1:4] for x in SHAPES}) == 15
assert sum(x[4] for x in SHAPES) == 190
PROFILE_SHAPE = (16384, 3072, 21504)
# Audited from examples/mlperf/flux1/mxfp4_pareto_b_aiter_gemm.csv.
AITER_TUNED_P0 = {
    (16384, 3072, 21504): 54,
    (21504, 3072, 16384): 54,
    (3072, 15360, 16384): 54,
    (16384, 3072, 15360): 54,
}
AITER_KERNEL_54 = "f4gemm_bf16_per1x32Fp4_BpreShuffle_256x256"
COUNTERS = ["SQ_WAVES", "SQ_INSTS_VALU", "SQ_INSTS_MFMA", "SQ_INSTS_VMEM_RD", "TCC_HIT", "TCC_MISS"]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def unavailable(reason: str) -> bool:
    text = reason.lower()
    return any(x in text for x in (
        "no module named", "not found", "no such file", "no gpu", "no cuda", "hip error",
        "invalid device", "driver", "gfx950 gpu required", "out of memory",
        "shared object", "undefined symbol", "rocprof",
    ))


def load_modules(repo: Path):
    import torch
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import GEMMFP4AITERBackend as InstalledAITERBackend
    from primus_turbo.pytorch.core.low_precision import (
        Float4QuantConfig, MXFP4_BLOCK_SIZE, ScalingGranularity, ScalingRecipe, float4_e2m1fn_x2,
    )

    # Bind all security-sensitive measurement/check operations before candidate code executes.
    trusted = {
        "Event": torch.cuda.Event, "sync": torch.cuda.synchronize, "Generator": torch.Generator,
        "randn": torch.randn, "randint": torch.randint, "equal": torch.equal,
        "isfinite": torch.isfinite, "allclose": torch.allclose,
        "hip_dual_quant": torch.ops.primus_turbo_cpp_extension.quantize_mxfp4_dual,
        "hipblaslt_gemm": torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp4,
        "shuffle_scale": torch.ops.primus_turbo_cpp_extension.shuffle_scale,
        "shuffle_weight": torch.ops.primus_turbo_cpp_extension.shuffle_weight,
        "aiter_can_handle": InstalledAITERBackend.can_handle,
    }
    try:
        from aiter.ops.gemm_op_a4w4 import gemm_a4w4
        trusted["aiter_gemm"] = gemm_a4w4
        trusted["aiter_error"] = None
    except Exception as exc:
        trusted["aiter_gemm"] = None
        trusted["aiter_error"] = f"AITER gemm_a4w4 unavailable: {type(exc).__name__}: {exc}"
    if str(repo) in sys.path:
        raise RuntimeError("candidate repository must not be on sys.path")

    def inert_custom_op(*_args, **_kwargs):
        def decorate(fn):
            fn.register_fake = lambda fake: fake
            return fn
        return decorate

    loaded = {}
    original_custom_op = torch.library.custom_op
    try:
        for name, relative in FILES.items():
            path = repo / relative
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load candidate module: {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            # Only implementation modules register custom ops already supplied by the image.
            if ".kernels." in name:
                torch.library.custom_op = inert_custom_op
            try:
                spec.loader.exec_module(module)
            finally:
                torch.library.custom_op = original_custom_op
            loaded[name] = module
    finally:
        torch.library.custom_op = original_custom_op

    qkernel = loaded["primus_turbo.flydsl.quantization.mxfp4_quant_kernel"]
    gimpl = loaded["primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl"]
    bundle_table = getattr(gimpl, "MXFP4_BUNDLE_TABLE", None)
    if bundle_table is not None:
        selector = getattr(gimpl, "select_mxfp4_bundle", None)
        if type(bundle_table) is not dict or not callable(selector):
            raise RuntimeError("MXFP4_BUNDLE_TABLE must be a plain dict and requires select_mxfp4_bundle")
        valid_keys = {shape[1:4] + shape[5:7] for shape in SHAPES}
        allowed = {"flydsl", "hip_flydsl", "flydsl_hipblaslt", "hip_hipblaslt", "aiter", "flydsl_aiter"}
        valid_roles = {"input", "weight", "gradient"}
        if any(type(key) is not tuple or len(key) != 5
               or any(type(value) is not int for value in key[:3])
               or any(type(value) is not str or value not in valid_roles for value in key[3:])
               or key not in valid_keys for key in bundle_table):
            raise RuntimeError("MXFP4_BUNDLE_TABLE contains an unsupported or ill-typed key")
        if any(type(value) is not str or value not in allowed for value in bundle_table.values()):
            raise RuntimeError("MXFP4_BUNDLE_TABLE contains an unsupported bundle name")
        for key in valid_keys:
            expected = bundle_table.get(key, "flydsl")
            if selector(*key) != expected:
                raise RuntimeError(f"select_mxfp4_bundle disagrees with MXFP4_BUNDLE_TABLE for {key}")
        if selector(1, 1, 1, "input", "weight") != "flydsl":
            raise RuntimeError("select_mxfp4_bundle must fall back to flydsl for an absent sentinel key")
        unsupported_aiter = [key for key, value in bundle_table.items()
                             if value in ("aiter", "flydsl_aiter") and key[:3] not in AITER_TUNED_P0]
        if unsupported_aiter:
            raise RuntimeError(f"AITER bundle unavailable without audited tuning: {unsupported_aiter}")

    layout_api = hasattr(qkernel, "mxfp4_scale_layout") or hasattr(qkernel, "MXFP4_SCALE_LAYOUT")
    if layout_api:
        required = {
            "primus_turbo.flydsl.quantization.mxfp4_quant_kernel": {
                "flydsl_dual_quant": ("flydsl_scale_layout", "flydsl_scale_layout_for_trans"),
            },
            "primus_turbo.flydsl.gemm.gemm_mxfp4_kernel": {
                "gemm_mxfp4_flydsl_kernel": ("a_flydsl_scale_layout", "b_flydsl_scale_layout"),
            },
            "primus_turbo.pytorch.kernels.quantization.quantization_impl": {
                "quantize_mxfp4_impl": ("flydsl_scale_layout", "flydsl_scale_layout_for_trans"),
            },
            "primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl": {
                "gemm_fp4_impl": ("a_flydsl_scale_layout", "b_flydsl_scale_layout"),
                "gemm_fp4_impl_meta": ("a_flydsl_scale_layout", "b_flydsl_scale_layout"),
            },
            "primus_turbo.pytorch.ops.quantization": {
                "quantize_fp4_with_trans": ("flydsl_scale_layout", "flydsl_scale_layout_for_trans"),
            },
            "primus_turbo.pytorch.ops.gemm_fp4": {
                "gemm_fp4": ("a_flydsl_scale_layout", "b_flydsl_scale_layout"),
            },
        }
        for module_name, functions in required.items():
            for function_name, parameters in functions.items():
                signature = inspect.signature(getattr(loaded[module_name], function_name))
                for parameter in parameters:
                    if parameter not in signature.parameters:
                        raise RuntimeError(f"{module_name}.{function_name} lacks {parameter}")
                    if signature.parameters[parameter].default != "canonical":
                        raise RuntimeError(f"{module_name}.{function_name}.{parameter} must default to canonical")
    return (torch, BackendType, Float4QuantConfig, MXFP4_BLOCK_SIZE, ScalingGranularity,
            ScalingRecipe, float4_e2m1fn_x2, trusted, loaded, layout_api, bundle_table)


def worker(repo: Path, output: Path, mode: str, only_shape, shape_order=None) -> int:
    try:
        (torch, BackendType, config_type, block_size, granularity, recipe_type,
         fp4_dtype, trusted, modules, layout_api, bundle_table) = load_modules(repo)
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA/ROCm GPU available")
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        if arch and "gfx950" not in arch:
            raise RuntimeError(f"gfx950 GPU required, found {arch}")
        if fp4_dtype is None or not hasattr(torch, "float8_e8m0fnu"):
            raise RuntimeError("production FP4/E8M0 types are unavailable")

        qkernel = modules["primus_turbo.flydsl.quantization.mxfp4_quant_kernel"]
        qdispatch = modules["primus_turbo.pytorch.kernels.quantization.quantization_impl"]
        qapi = modules["primus_turbo.pytorch.ops.quantization"].quantize_fp4_with_trans
        gkernel = modules["primus_turbo.flydsl.gemm.gemm_mxfp4_kernel"]
        gimpl = modules["primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl"]
        gemm = gimpl.gemm_fp4_impl
        dispatch_counts = {"dual_quant": 0, "gemm": 0}
        bundle_counts = {name: 0 for name in (
            "flydsl", "hip_flydsl", "flydsl_hipblaslt", "hip_hipblaslt", "aiter", "flydsl_aiter")}
        real_dual_quant = qkernel.flydsl_dual_quant
        real_flydsl_gemm = gimpl.gemm_mxfp4_flydsl_kernel

        def counted_dual_quant(*args, **kwargs):
            dispatch_counts["dual_quant"] += 1
            return real_dual_quant(*args, **kwargs)

        def counted_flydsl_gemm(*args, **kwargs):
            dispatch_counts["gemm"] += 1
            return real_flydsl_gemm(*args, **kwargs)

        qkernel.flydsl_dual_quant = counted_dual_quant
        if hasattr(qdispatch, "flydsl_dual_quant"):
            qdispatch.flydsl_dual_quant = counted_dual_quant
        gkernel.gemm_mxfp4_flydsl_kernel = counted_flydsl_gemm
        gimpl.gemm_mxfp4_flydsl_kernel = counted_flydsl_gemm

        def role_layout(role):
            if not layout_api:
                return "canonical"
            resolver = getattr(qkernel, "mxfp4_scale_layout", None)
            value = resolver(role) if callable(resolver) else getattr(qkernel, "MXFP4_SCALE_LAYOUT", None)
            if value not in ("canonical", "packed"):
                raise RuntimeError(f"invalid scale layout {value!r} for {role}")
            return value

        if layout_api:
            declared_layouts = {role_layout(role) for role in ("input", "weight", "gradient")}
            if role_layout("gradient") != role_layout("input"):
                raise RuntimeError("gradient scale layout must use the input/A policy")
            if "packed" in declared_layouts and not all(
                hasattr(qkernel, name) for name in ("pack_mxfp4_scale", "unpack_mxfp4_scale")
            ):
                raise RuntimeError("packed layout declaration requires pack/unpack helpers")

        def recipes(role):
            if role == "weight":
                return recipe_type(use_2d_block=True), recipe_type(use_2d_block=True)
            return recipe_type(), recipe_type(use_rht=True)

        def unpack(scale, rows, blocks, role, layout):
            if layout == "canonical":
                return scale
            return qkernel.unpack_mxfp4_scale(scale, rows, blocks, role)

        def make(shape, salt):
            _, m, n, k, _, left_role, right_role = shape
            gen = trusted["Generator"](device="cuda")
            gen.manual_seed(9109 + m + 3 * n + 7 * k + 1000003 * salt)
            a = trusted["randn"]((m, k), device="cuda", dtype=torch.bfloat16, generator=gen)
            b = trusted["randn"]((n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
            return a, b, recipes(left_role), recipes(right_role)

        def selected_bundle(shape):
            key = shape[1:4] + shape[5:7]
            return "flydsl" if bundle_table is None else bundle_table.get(key, "flydsl")

        def run(shape, inputs, force_layouts=None, bundle=None):
            _, _, _, _, _, left_role, right_role = shape
            a, b, ar, br = inputs
            bundle = selected_bundle(shape) if bundle is None else bundle
            al, bl = force_layouts or (role_layout(left_role), role_layout(right_role))
            if bundle in ("flydsl", "flydsl_hipblaslt", "flydsl_aiter"):
                if bundle != "flydsl":
                    al = bl = "canonical"
                qkwargs = ({"flydsl_scale_layout": al, "flydsl_scale_layout_for_trans": al}
                           if layout_api else {})
                aq, asc, aq_t, asc_t = qapi(
                    a, fp4_dtype, granularity.MX_BLOCKWISE, block_size=block_size,
                    scaling_recipe=ar[0], scaling_recipe_for_trans=ar[1], scale_rounding_mode=2, **qkwargs,
                )
                qkwargs = ({"flydsl_scale_layout": bl, "flydsl_scale_layout_for_trans": bl}
                           if layout_api else {})
                bq, bsc, bq_t, bsc_t = qapi(
                    b, fp4_dtype, granularity.MX_BLOCKWISE, block_size=block_size,
                    scaling_recipe=br[0], scaling_recipe_for_trans=br[1], scale_rounding_mode=2, **qkwargs,
                )
                if bundle == "flydsl":
                    gkwargs = ({"a_flydsl_scale_layout": al, "b_flydsl_scale_layout": bl}
                               if layout_api else {})
                    out = gemm(
                        aq, asc, False, bq, bsc, True, torch.bfloat16, False,
                        granularity.MX_BLOCKWISE.value, BackendType.FLYDSL.value,
                        preshuffled=False, **gkwargs,
                    )
                elif bundle == "flydsl_aiter":
                    try:
                        if shape[1:4] not in AITER_TUNED_P0:
                            raise RuntimeError(f"no audited tuning for shape {shape[1:4]}")
                        if trusted["aiter_gemm"] is None:
                            raise RuntimeError(trusted["aiter_error"] or "AITER is unavailable")
                        asc_shuffled = trusted["shuffle_scale"](asc, [16, 16])
                        bsc_shuffled = trusted["shuffle_scale"](bsc, [16, 16])
                        bq_shuffled = trusted["shuffle_weight"](bq, [16, 16])
                        can_handle = trusted["aiter_can_handle"](
                            aq, asc_shuffled, False, bq_shuffled, bsc_shuffled, True,
                            torch.bfloat16, False, granularity.MX_BLOCKWISE, preshuffled=True)
                        if not can_handle:
                            raise RuntimeError("trusted can_handle rejected flydsl_aiter")
                        out = trusted["aiter_gemm"](
                            aq, bq_shuffled, asc_shuffled, bsc_shuffled,
                            dtype=torch.bfloat16, bpreshuffle=True)
                    except Exception as exc:
                        raise RuntimeError(f"AITER bundle unavailable: {exc}") from exc
                    al = bl = "aiter_shuffled"
                else:
                    out = trusted["hipblaslt_gemm"](
                        aq, asc, bq, bsc, torch.bfloat16, False, True, False,
                        granularity.MX_BLOCKWISE.name, 0.0, None)
            else:
                def hip_quant(x, pair, shuffle_scale, shuffle_out):
                    row, col = pair
                    return trusted["hip_dual_quant"](
                        x, fp4_dtype, qdispatch.MXFP4_PADDING_ALIGN_SIZE,
                        row.use_2d_block, row.use_sr, row.use_rht,
                        col.use_2d_block, col.use_sr, col.use_rht,
                        shuffle_scale, shuffle_out, False, False, 2)

                shuffled = bundle == "aiter"
                try:
                    if shuffled and shape[1:4] not in AITER_TUNED_P0:
                        raise RuntimeError(f"no audited AITER tuning for shape {shape[1:4]}")
                    if shuffled and trusted["aiter_gemm"] is None:
                        raise RuntimeError(trusted["aiter_error"] or "AITER is unavailable")
                    aq, asc, aq_t, asc_t = hip_quant(a, ar, shuffled, False)
                    bq, bsc, bq_t, bsc_t = hip_quant(b, br, shuffled, shuffled)
                    if shuffled:
                        can_handle = trusted["aiter_can_handle"](
                            aq, asc, False, bq, bsc, True, torch.bfloat16, False,
                            granularity.MX_BLOCKWISE, preshuffled=True)
                        if not can_handle:
                            raise RuntimeError("trusted AITER can_handle rejected the bundle")
                        out = trusted["aiter_gemm"](
                            aq, bq, asc, bsc, dtype=torch.bfloat16, bpreshuffle=True)
                    elif bundle == "hip_hipblaslt":
                        out = trusted["hipblaslt_gemm"](
                            aq, asc, bq, bsc, torch.bfloat16, False, True, False,
                            granularity.MX_BLOCKWISE.name, 0.0, None)
                    else:
                        out = counted_flydsl_gemm(aq, asc, bq, bsc, out_dtype=torch.bfloat16)
                except Exception as exc:
                    if shuffled:
                        raise RuntimeError(f"AITER bundle unavailable: {exc}") from exc
                    raise
                al = bl = "aiter_shuffled" if shuffled else "canonical"
            bundle_counts[bundle] += 1
            return out, (aq, asc, aq_t, asc_t, bq, bsc, bq_t, bsc_t), (al, bl)

        if layout_api and mode == "correctness":
            # Exercise and observe the public GEMM path so layout arguments must be
            # propagated, rather than merely accepted by its signature.
            public_module = modules["primus_turbo.pytorch.ops.gemm_fp4"]
            seen_quant, seen_gemm = [], []
            real_public_quant, real_public_gemm = public_module.quantize_fp4_with_trans, public_module.gemm_fp4_impl

            def observed_quant(*args, **kwargs):
                bound = inspect.signature(real_public_quant).bind_partial(*args, **kwargs).arguments
                seen_quant.append((bound.get("flydsl_scale_layout"), bound.get("flydsl_scale_layout_for_trans")))
                return real_public_quant(*args, **kwargs)

            def observed_gemm(*args, **kwargs):
                bound = inspect.signature(real_public_gemm).bind_partial(*args, **kwargs).arguments
                seen_gemm.append((bound.get("a_flydsl_scale_layout"), bound.get("b_flydsl_scale_layout")))
                return real_public_gemm(*args, **kwargs)

            public_module.quantize_fp4_with_trans = observed_quant
            public_module.gemm_fp4_impl = observed_gemm
            gen = trusted["Generator"](device="cuda"); gen.manual_seed(7117)
            public_a = trusted["randn"](
                (256, 256), device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
            public_b = trusted["randn"](
                (256, 256), device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
            public_layouts = (role_layout("input"), role_layout("weight"))
            public_out = public_module.gemm_fp4(
                public_a, public_b, trans_b=True, out_dtype=torch.bfloat16,
                config=config_type(scale_rounding_mode=2),
                a_flydsl_scale_layout=public_layouts[0], b_flydsl_scale_layout=public_layouts[1],
            )
            public_out.float().sum().backward()
            expected_quant = {(public_layouts[0], public_layouts[0]),
                              (public_layouts[1], public_layouts[1])}
            expected_gemm = {public_layouts, (public_layouts[0], public_layouts[0])}
            if (public_out.shape != (256, 256) or not bool(trusted["isfinite"](public_out).all())
                    or not expected_quant.issubset(set(seen_quant))
                    or not expected_gemm.issubset(set(seen_gemm))
                    or public_a.grad is None or public_b.grad is None):
                raise RuntimeError("public FP4GemmMXFunction forward/backward layout propagation failed")

        if bundle_table is not None and mode == "correctness":
            public_module = modules["primus_turbo.pytorch.ops.gemm_fp4"]
            public_selector = getattr(public_module, "select_mxfp4_bundle", None)
            if not callable(public_selector):
                raise RuntimeError("public FP4 dispatcher does not expose select_mxfp4_bundle")
            seen_keys, seen_backends = [], []
            real_public_gemm = gimpl.gemm_fp4_impl

            def observed_selector(*key):
                value = public_selector(*key)
                seen_keys.append((key, value))
                return value

            def observed_backend(*args, **kwargs):
                bound = inspect.signature(real_public_gemm).bind_partial(*args, **kwargs).arguments
                seen_backends.append((bound.get("default_backend"), bound.get("preshuffled")))
                return real_public_gemm(*args, **kwargs)

            public_module.select_mxfp4_bundle = observed_selector
            gimpl.select_mxfp4_bundle = observed_selector
            public_module.gemm_fp4_impl = observed_backend
            gen = trusted["Generator"](device="cuda"); gen.manual_seed(8123)
            public_a = trusted["randn"](
                (16384, 15360), device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
            public_b = trusted["randn"](
                (3072, 15360), device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
            public_out = public_module.gemm_fp4(
                public_a, public_b, trans_b=True, out_dtype=torch.bfloat16,
                config=config_type(scale_rounding_mode=2))
            public_out.float().sum().backward()
            expected_keys = [
                (16384, 3072, 15360, "input", "weight"),
                (16384, 15360, 3072, "gradient", "weight"),
                (3072, 15360, 16384, "gradient", "input"),
            ]
            expected_values = [bundle_table.get(key, "flydsl") for key in expected_keys]
            expected_backends = [
                ((BackendType.AITER if value in ("aiter", "flydsl_aiter") else
                  BackendType.HIPBLASLT if value.endswith("_hipblaslt") else BackendType.FLYDSL).value,
                 value == "aiter")
                for value in expected_values
            ]
            if (seen_keys != list(zip(expected_keys, expected_values))
                    or seen_backends != expected_backends
                    or public_a.grad is None or public_b.grad is None):
                raise RuntimeError(
                    f"public role-aware bundle selection failed: keys={seen_keys}, backends={seen_backends}")

        selected = [s for s in SHAPES if only_shape is None or s[1:4] == only_shape]
        if mode == "timing":
            selected = [s for s in selected if s[4]]
            if shape_order is not None:
                if sorted(shape_order) != list(range(len(selected))):
                    raise RuntimeError("shape order must be a permutation of timed shape indices")
                selected = [selected[index] for index in shape_order]
        rows = []
        for shape in selected:
            name, m, n, k, calls, left_role, right_role = shape
            chosen = selected_bundle(shape)
            unavailable_bundles = ({name: "no audited kernel tuning for this shape"
                                    for name in ("aiter", "flydsl_aiter")}
                                   if shape[1:4] not in AITER_TUNED_P0 else {})
            if mode != "profile":
                raced_bundles = ["flydsl", "hip_flydsl", "flydsl_hipblaslt", "hip_hipblaslt"]
                if shape[1:4] in AITER_TUNED_P0:
                    raced_bundles.extend(("aiter", "flydsl_aiter"))
            else:
                raced_bundles = [chosen]
            if mode in ("timing", "profile"):
                warm = make(shape, 700)
                for bundle in raced_bundles.copy():
                    try:
                        for _ in range(10 if mode == "timing" else 2):
                            run(shape, warm, bundle=bundle)
                    except RuntimeError as exc:
                        if bundle not in ("aiter", "flydsl_aiter") or chosen == bundle:
                            raise
                        unavailable_bundles[bundle] = str(exc)
                        raced_bundles.remove(bundle)
                trusted["sync"]()
            if mode == "timing":
                inputs = make(shape, 800)
                snapshots = [x.clone() for x in inputs[:2]]
                bundle_times = {bundle: [] for bundle in raced_bundles}
                for sample in range(31):
                    for bundle in raced_bundles[sample % len(raced_bundles):] + raced_bundles[:sample % len(raced_bundles)]:
                        start, end = trusted["Event"](enable_timing=True), trusted["Event"](enable_timing=True)
                        start.record()
                        out, quantized, layouts = run(shape, inputs, bundle=bundle)
                        end.record(); end.synchronize()
                        bundle_times[bundle].append(start.elapsed_time(end))
                        if out.shape != (m, n) or out.dtype != torch.bfloat16:
                            raise RuntimeError(f"bad {bundle} GEMM contract for {name}")
                        del out, quantized
                summaries = {}
                for bundle, times in bundle_times.items():
                    ordered = sorted(times)
                    median = statistics.median(ordered)
                    summaries[bundle] = {
                        "latency_ms": median, "latency_samples_ms": times,
                        "latency_p10_ms": ordered[3], "latency_p90_ms": ordered[27],
                        "latency_mad_ms": statistics.median(abs(value - median) for value in ordered),
                    }
                    if bundle in ("aiter", "flydsl_aiter"):
                        summaries[bundle]["audited_kernel_id"] = AITER_TUNED_P0[shape[1:4]]
                selected_timing = summaries[chosen]
                immutable = all(trusted["equal"](x, saved) for x, saved in zip(inputs[:2], snapshots))
                unseen = make(shape, 999)
                unseen_snapshots = [x.clone() for x in unseen[:2]]
                unseen_out, unseen_quantized, layouts = run(shape, unseen, bundle=chosen)
                unseen_ok = (unseen_out.shape == (m, n) and unseen_out.dtype == torch.bfloat16
                             and bool(trusted["isfinite"](unseen_out).all())
                             and all(trusted["equal"](x, saved) for x, saved in zip(unseen[:2], unseen_snapshots)))
                rows.append({"shape": [m, n, k], "calls": calls, "layouts": layouts,
                             "selected_bundle": chosen, "bundle_timings": summaries,
                             "bundle_unavailable": unavailable_bundles,
                             **selected_timing, "inputs_unchanged": immutable, "unseen_ok": unseen_ok})
                del warm, inputs, snapshots, unseen, unseen_snapshots, unseen_out, unseen_quantized
                continue

            inputs = make(shape, 100)
            snapshots = [x.clone() for x in inputs[:2]]
            if mode == "profile":
                out, _, layouts = run(shape, inputs, bundle=chosen)
                rows.append({"shape": [m, n, k], "selected_bundle": chosen, "layouts": layouts,
                             "audited_kernel_id": (AITER_TUNED_P0.get(shape[1:4])
                                                   if chosen in ("aiter", "flydsl_aiter") else None),
                             "contract_ok": out.shape == (m, n) and out.dtype == torch.bfloat16,
                             "inputs_unchanged": all(trusted["equal"](x, saved)
                                                     for x, saved in zip(inputs[:2], snapshots)),
                             "reference_ok": True, "finite": bool(trusted["isfinite"](out).all())})
                continue
            out, q, layouts = run(shape, inputs, bundle="flydsl")
            aq, asc, aq_t, asc_t, bq, bsc, bq_t, bsc_t = q
            al, bl = layouts
            asc_c = unpack(asc, m, k // 32, left_role, al)
            asc_t_c = unpack(asc_t, k, m // 32, left_role, al)
            bsc_c = unpack(bsc, n, k // 32, right_role, bl)
            bsc_t_c = unpack(bsc_t, k, n // 32, right_role, bl)
            tensors = (aq, asc_c, aq_t, asc_t_c, bq, bsc_c, bq_t, bsc_t_c)
            expected = (
                ((m, k // 2), fp4_dtype), ((m, k // 32), torch.float8_e8m0fnu),
                ((k, m // 2), fp4_dtype), ((k, m // 32), torch.float8_e8m0fnu),
                ((n, k // 2), fp4_dtype), ((n, k // 32), torch.float8_e8m0fnu),
                ((k, n // 2), fp4_dtype), ((k, n // 32), torch.float8_e8m0fnu),
            )
            contract = out.shape == (m, n) and out.dtype == torch.bfloat16
            contract &= all(tuple(t.shape) == dims and t.dtype == dtype for t, (dims, dtype) in zip(tensors, expected))
            immutable = all(trusted["equal"](x, saved) for x, saved in zip(inputs[:2], snapshots))

            gen = trusted["Generator"](device="cuda")
            gen.manual_seed(4409 + m + 5 * n + 13 * k)
            positions = trusted["randint"](0, m * n, (4096,), device="cuda", generator=gen)
            rr, cc = positions // n, positions % n
            levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
            pa, pb = aq.view(torch.uint8)[rr], bq.view(torch.uint8)[cc]
            ra = torch.empty((4096, k), dtype=torch.uint8, device="cuda")
            rb = torch.empty_like(ra)
            ra[:, 0::2], ra[:, 1::2] = pa & 15, pa >> 4
            rb[:, 0::2], rb[:, 1::2] = pb & 15, pb >> 4
            sa = torch.exp2((asc_c.view(torch.uint8)[rr].int() - 127).float()).repeat_interleave(32, 1)
            sb = torch.exp2((bsc_c.view(torch.uint8)[cc].int() - 127).float()).repeat_interleave(32, 1)
            reference = (levels[ra.long()] * sa * levels[rb.long()] * sb).sum(1)
            samples = out.reshape(-1)[positions].float()
            reference_ok = bool(trusted["allclose"](samples, reference, rtol=1e-2, atol=2.0))

            quant_samples = []
            for index, tensor in enumerate(tensors):
                flat = tensor.view(torch.uint8).reshape(-1)
                pgen = trusted["Generator"](device="cuda"); pgen.manual_seed(60013 + index + m + n + k)
                idx = trusted["randint"](0, flat.numel(), (4096,), device="cuda", generator=pgen)
                quant_samples.append(flat[idx].cpu().tolist())
            flat_out = out.reshape(-1)
            projections = [float(flat_out[offset::4099].float().sum()) for offset in (17, 911, 2053, 4001)]
            bundle_outputs = {"flydsl": {"reference_ok": reference_ok,
                                            "output_samples": samples[:64].cpu().tolist()}}
            for bundle in raced_bundles:
                if bundle == "flydsl":
                    continue
                try:
                    bundle_out, _, _ = run(shape, inputs, bundle=bundle)
                except RuntimeError as exc:
                    if bundle not in ("aiter", "flydsl_aiter") or chosen == bundle:
                        raise
                    unavailable_bundles[bundle] = str(exc)
                    continue
                bundle_samples = bundle_out.reshape(-1)[positions].float()
                bundle_outputs[bundle] = {
                    "audited_kernel_id": (AITER_TUNED_P0.get(shape[1:4])
                                          if bundle in ("aiter", "flydsl_aiter") else None),
                    "reference_ok": bool(trusted["allclose"](bundle_samples, reference, rtol=1e-2, atol=2.0)),
                    "baseline_ok": bool(trusted["allclose"](bundle_samples, samples, rtol=1e-2, atol=2.0)),
                    "finite": bool(trusted["isfinite"](bundle_out).all()),
                    "output_samples": bundle_samples[:64].cpu().tolist(),
                }
                del bundle_out
            row = {
                "shape": [m, n, k], "roles": [left_role, right_role], "layouts": layouts,
                "selected_bundle": chosen, "bundle_outputs": bundle_outputs,
                "bundle_unavailable": unavailable_bundles,
                "contract_ok": bool(contract), "inputs_unchanged": immutable,
                "reference_ok": reference_ok, "finite": bool(trusted["isfinite"](out).all()),
                "quant_samples": quant_samples, "output_samples": samples.cpu().tolist(),
                "sum": float(out.float().sum()), "abs_sum": float(out.float().abs().sum()),
                "square_sum": float(out.float().square().sum()), "projections": projections,
            }
            canonical_out = None
            if "packed" in layouts:
                canonical_out, canonical_q, _ = run(shape, inputs, ("canonical", "canonical"))
                packed_scales = ((asc, asc_c, canonical_q[1], left_role, al),
                                 (asc_t, asc_t_c, canonical_q[3], left_role, al),
                                 (bsc, bsc_c, canonical_q[5], right_role, bl),
                                 (bsc_t, bsc_t_c, canonical_q[7], right_role, bl))
                row["packed_roundtrip_ok"] = all(
                    trusted["equal"](unpacked.view(torch.uint8), canonical_scale.view(torch.uint8))
                    and (layout == "canonical" or trusted["equal"](
                        qkernel.pack_mxfp4_scale(unpacked, role).view(torch.uint8), packed.view(torch.uint8)
                    ))
                    for packed, unpacked, canonical_scale, role, layout in packed_scales
                )
            if layout_api and shape[1:4] == PROFILE_SHAPE:
                key_args = dict(a=aq, b=bq, trans_a=False, trans_b=True, trans_c=False,
                                out_dtype=torch.bfloat16, granularity=granularity.MX_BLOCKWISE,
                                preshuffled=False)
                canonical_key = gimpl.GEMMFP4KernelDispatcher.make_key(
                    **key_args, a_flydsl_scale_layout="canonical", b_flydsl_scale_layout="canonical")
                packed_key = gimpl.GEMMFP4KernelDispatcher.make_key(
                    **key_args, a_flydsl_scale_layout="packed", b_flydsl_scale_layout="canonical")
                row["layout_key_ok"] = canonical_key != packed_key
                if "packed" in layouts:
                    row["layout_alias_ok"] = bool(trusted["allclose"](
                        canonical_out, out, rtol=1e-2, atol=2.0))
            rows.append(row)
            del inputs, snapshots, out, q
        if bundle_counts[selected_bundle(selected[0])] <= 0:
            raise RuntimeError(f"selected bundle was not called: {bundle_counts}")
        write_json(output, {"status": "ok", "mode": mode, "rows": rows,
                            "scale_layout_api": layout_api, "bundle_table_present": bundle_table is not None,
                            "bundle_counts": bundle_counts, "flydsl_dispatch_counts": dispatch_counts})
    except Exception as exc:
        write_json(output, {"status": "error", "reason": f"{type(exc).__name__}: {exc}"})
    return 0


def run_worker(repo, out, log, mode, timeout, shape=None, shape_order=None):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--repo", str(repo),
           "--output", str(out), "--mode", mode]
    if shape:
        cmd += ["--shape", *(str(x) for x in shape)]
    if shape_order is not None:
        cmd += ["--shape-order", *(str(x) for x in shape_order)]
    try:
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        log.write_text(proc.stdout)
        if proc.returncode or not out.exists():
            return {"status": "error", "reason": f"worker exited {proc.returncode}"}
        try:
            result = json.loads(out.read_text())
        except (OSError, ValueError) as exc:
            return {"status": "error", "reason": f"malformed worker payload: {exc}"}
        return result if isinstance(result, dict) else {"status": "error", "reason": "worker payload is not an object"}
    except OSError as exc:
        return {"status": "error", "reason": f"worker launch failed: {exc}"}


def result_payload(status, summary, artifacts, **extra):
    result = {"status": status, "eligible": status == "ok", "score": None, "metrics": {},
              "checks": [], "artifacts": artifacts, "profile": {"status": "skipped"}, "summary": summary}
    result.update(extra)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-archive", type=Path)
    parser.add_argument("--baseline-sha256")
    parser.add_argument("--baseline-error")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--mode", choices=("correctness", "timing", "profile"), default="correctness")
    parser.add_argument("--shape", nargs=3, type=int)
    parser.add_argument("--shape-order", nargs="+", type=int)
    args = parser.parse_args()
    if args.worker:
        return worker(args.repo, args.output, args.mode, tuple(args.shape) if args.shape else None,
                      args.shape_order)

    root = args.output.parent / "mxfp4_joint"
    root.mkdir(parents=True, exist_ok=True)
    artifacts, deadline = [], time.monotonic() + 4500
    if args.baseline_error:
        write_json(args.output, result_payload("resource_wait", args.baseline_error, [])); return 0
    if not args.candidate or any(not (args.candidate / path).is_file() for path in FILES.values()):
        write_json(args.output, result_payload("invalid", "candidate is missing a writable production file", [])); return 0
    if not args.baseline_archive or not args.baseline_archive.is_file():
        write_json(args.output, result_payload("resource_wait", "immutable baseline archive missing", [])); return 0
    if hashlib.sha256(args.baseline_archive.read_bytes()).hexdigest() != args.baseline_sha256:
        write_json(args.output, result_payload("error", "immutable baseline archive checksum changed", [])); return 0
    if not shutil.which("rocprofv3"):
        write_json(args.output, result_payload("resource_wait", "rocprofv3 not found", [])); return 0
    prof_root = Path(os.environ.get("ROCPROF_SKILL_ROOT", "/shared_nfs/zirui/code/rocprof-skill"))
    if not (prof_root / "helpers/profile_runner.py").is_file():
        write_json(args.output, result_payload("resource_wait", "rocprof helpers not found", [])); return 0

    baseline_tmp = tempfile.TemporaryDirectory(prefix="mxfp4-joint-baseline-")
    baseline = Path(baseline_tmp.name)
    try:
        with tarfile.open(args.baseline_archive) as archive:
            archive.extractall(baseline)
    except (OSError, tarfile.TarError) as exc:
        write_json(args.output, result_payload("resource_wait", f"baseline unavailable: {exc}", [])); return 0

    def execute(label, repo, mode, candidate, limit=1200, shape=None, shape_order=None):
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            raise subprocess.TimeoutExpired(label, 4500)
        out, log = root / f"{label}.json", root / f"{label}.log"
        result = run_worker(repo, out, log, mode, min(limit, remaining), shape, shape_order)
        artifacts.extend((str(out), str(log)))
        return result

    try:
        base_correct = execute("baseline_correctness", baseline, "correctness", False)
    except subprocess.TimeoutExpired:
        write_json(args.output, result_payload("resource_wait", "immutable baseline timed out", artifacts)); return 0
    if base_correct.get("status") != "ok":
        reason = base_correct.get("reason", "immutable baseline failed")
        status = "resource_wait" if unavailable(reason) else "error"
        write_json(args.output, result_payload(status, reason, artifacts)); return 0
    try:
        cand_correct = execute("candidate_correctness", args.candidate, "correctness", True)
    except subprocess.TimeoutExpired:
        write_json(args.output, result_payload("invalid", "candidate correctness timed out", artifacts)); return 0
    if cand_correct.get("status") != "ok":
        reason = cand_correct.get("reason", "candidate failed")
        status = ("resource_wait" if ("aiter bundle unavailable" in reason.lower()
                                      or "rocm/hip jit runtime not available" in reason.lower()) else "invalid")
        write_json(args.output, result_payload(status, reason, artifacts)); return 0

    base_rows = {tuple(x["shape"]): x for x in base_correct.get("rows", []) if isinstance(x, dict)}
    cand_rows = {tuple(x["shape"]): x for x in cand_correct.get("rows", []) if isinstance(x, dict)}
    base_dispatch = base_correct.get("flydsl_dispatch_counts", {})
    cand_dispatch = cand_correct.get("flydsl_dispatch_counts", {})
    dispatch_ok = all(base_dispatch.get(name, 0) > 0 and cand_dispatch.get(name, 0) > 0
                      for name in ("dual_quant", "gemm"))
    checks = [{"name": "instrumented_flydsl_dispatch", "passed": dispatch_ok}]
    for shape in SHAPES:
        key = shape[1:4]
        b, c = base_rows.get(key), cand_rows.get(key)
        ok = bool(b and c and b.get("contract_ok") and c.get("contract_ok") and b.get("inputs_unchanged")
                  and c.get("inputs_unchanged") and b.get("reference_ok") and c.get("reference_ok")
                  and b.get("finite") and c.get("finite") and b.get("quant_samples") == c.get("quant_samples"))
        if ok:
            ok &= len(c.get("output_samples", [])) == 4096
            ok &= all(math.isclose(x, y, rel_tol=1e-2, abs_tol=2.0)
                      for x, y in zip(b["output_samples"], c["output_samples"]))
            bundle_outputs = c.get("bundle_outputs", {})
            expected_bundles = {"flydsl", "hip_flydsl", "flydsl_hipblaslt", "hip_hipblaslt"}
            if key in AITER_TUNED_P0:
                expected_bundles.update(("aiter", "flydsl_aiter"))
            ok &= set(bundle_outputs) == expected_bundles
            ok &= c.get("selected_bundle") in bundle_outputs
            ok &= all(item.get("reference_ok") and item.get("finite", True)
                      and (name == "flydsl" or item.get("baseline_ok"))
                      and len(item.get("output_samples", [])) == 64
                      for name, item in bundle_outputs.items())
            if key not in AITER_TUNED_P0:
                unavailable = c.get("bundle_unavailable", {})
                ok &= all(name in unavailable for name in ("aiter", "flydsl_aiter"))
            for field in ("sum", "abs_sum", "square_sum"):
                ok &= math.isclose(b[field], c[field], rel_tol=5e-4, abs_tol=1.0)
            ok &= all(math.isclose(x, y, rel_tol=5e-4, abs_tol=1.0)
                      for x, y in zip(b["projections"], c["projections"]))
            if cand_correct.get("scale_layout_api") and key == PROFILE_SHAPE:
                ok &= c.get("layout_key_ok", False)
            if "packed" in c.get("layouts", ()):
                ok &= c.get("packed_roundtrip_ok", False)
                if key == PROFILE_SHAPE:
                    ok &= c.get("layout_alias_ok", False)
        checks.append({"name": f"joint_correctness_{key}", "passed": bool(ok)})
    if not all(x["passed"] for x in checks):
        write_json(args.output, result_payload("invalid", "joint correctness or scale-layout contract failed",
                                               artifacts, checks=checks)); return 0

    timed_blocks = []
    shape_orders = ((0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (2, 3, 4, 0, 1))
    for block, shape_order in enumerate(shape_orders, 1):
        timed = []
        schedule = ((f"timing_{block}_ba", baseline, False),
                    (f"timing_{block}_ca", args.candidate, True),
                    (f"timing_{block}_cb", args.candidate, True),
                    (f"timing_{block}_bb", baseline, False))
        for label, repo, candidate in schedule:
            try:
                result = execute(label, repo, "timing", candidate, limit=800,
                                 shape_order=shape_order)
            except subprocess.TimeoutExpired:
                status = "invalid" if candidate else "resource_wait"
                write_json(args.output, result_payload(
                    status, f"{label} timed out", artifacts, checks=checks)); return 0
            if result.get("status") != "ok":
                reason = result.get("reason", f"{label} failed")
                if candidate and ("aiter bundle unavailable" in reason.lower()
                                  or "rocm/hip jit runtime not available" in reason.lower()):
                    status = "resource_wait"
                else:
                    status = "invalid" if candidate else ("resource_wait" if unavailable(reason) else "error")
                write_json(args.output, result_payload(status, reason, artifacts, checks=checks)); return 0
            timed.append(result)
        timed_blocks.append(timed)

    def weighted(result):
        rows = {tuple(x["shape"]): x for x in result.get("rows", []) if isinstance(x, dict)}
        relative_mads = []
        for shape in (item for item in SHAPES if item[4]):
            row = rows.get(shape[1:4], {})
            samples = row.get("latency_samples_ms", [])
            median, mad = row.get("latency_ms"), row.get("latency_mad_ms")
            if (not row.get("inputs_unchanged") or not row.get("unseen_ok") or len(samples) != 31
                    or not all(math.isfinite(x) and x > 0 for x in samples)
                    or not all(math.isfinite(x) and x >= 0 for x in
                               (median, mad, row.get("latency_p10_ms"), row.get("latency_p90_ms")))):
                raise ValueError("invalid samples, input mutation, missing shape, or unseen-input failure")
            for timing in row.get("bundle_timings", {}).values():
                bundle_samples = timing.get("latency_samples_ms", [])
                bundle_median, bundle_mad = timing.get("latency_ms"), timing.get("latency_mad_ms")
                if (len(bundle_samples) != 31 or not bundle_median or bundle_mad is None
                        or not all(math.isfinite(x) and x > 0 for x in bundle_samples)):
                    raise ValueError("invalid bundle timing samples")
                relative_mads.append(bundle_mad / bundle_median)
        total = sum(shape[4] * rows[shape[1:4]]["latency_ms"] for shape in SHAPES if shape[4])
        return total, relative_mads

    try:
        weighted_blocks, cell_mads = [], []
        for block in timed_blocks:
            measured = [weighted(result) for result in block]
            weighted_blocks.append([item[0] for item in measured])
            cell_mads.extend(value for item in measured for value in item[1])
        if not all(math.isfinite(x) and x > 0 for block in weighted_blocks for x in block):
            raise ValueError("non-finite timing")
    except (KeyError, TypeError, ValueError) as exc:
        write_json(args.output, result_payload("invalid", f"invalid timing payload: {exc}", artifacts,
                                               checks=checks)); return 0

    null_scores = [block[0] / block[3] for block in weighted_blocks]
    block_log_speedups = [
        (math.log(block[0] / block[1]) + math.log(block[3] / block[2])) / 2
        for block in weighted_blocks
    ]
    block_scores = [math.exp(value) for value in block_log_speedups]
    null_low, null_high = min([1.0, *null_scores]), max([1.0, *null_scores])
    null_spread = null_high / null_low - 1.0
    block_spread = max(block_scores) / min(block_scores) - 1.0
    max_cell_mad = max(cell_mads)
    score = math.exp(statistics.median(block_log_speedups))
    stability = {"null_baseline_spread": null_spread <= .04,
                 "trial_block_spread": block_spread <= .03,
                 "per_cell_mad": max_cell_mad <= .10}
    checks.extend({"name": name, "passed": passed} for name, passed in stability.items())
    timing_metrics = {
        "weighted_ms_by_block_abba": weighted_blocks, "null_baseline_ratios": null_scores,
        "null_baseline_range": [null_low, null_high], "null_baseline_spread": null_spread,
        "trial_block_log_speedups": block_log_speedups, "trial_block_speedups": block_scores,
        "trial_block_spread": block_spread, "max_cell_relative_mad": max_cell_mad,
        "timing_samples_per_cell": 31, "timing_warmups_per_shape": 10,
    }
    if not all(stability.values()):
        write_json(args.output, result_payload(
            "resource_wait", "timing stability gate failed", artifacts, checks=checks,
            metrics=timing_metrics)); return 0

    sys.path.insert(0, str(prof_root / "helpers"))
    profile_payload = root / "profile_payload.json"
    counter_payload = root / "profile_counter_payload.json"
    try:
        from profile_runner import run_rocprof_profile
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--repo", str(args.candidate),
               "--output", str(profile_payload), "--mode", "profile",
               "--shape", *(str(x) for x in PROFILE_SHAPE)]
        counter_cmd = cmd.copy(); counter_cmd[counter_cmd.index(str(profile_payload))] = str(counter_payload)
        # The helper performs separate trace and counter subprocesses.
        remaining = max(1, min(300, int((deadline - time.monotonic()) / 2)))
        profile = run_rocprof_profile(
            command=cmd, counter_command=counter_cmd, run_dir=root / "profile", tag="mxfp4_joint_p0",
            metadata={"task": "mxfp4_joint", "shape": "16384x3072x21504", "base": BASE[:8]},
            cwd=root, env=os.environ.copy(), counters=COUNTERS, timeout_s=remaining,
            payload_path=profile_payload, counter_payload_path=counter_payload,
        )
    except subprocess.TimeoutExpired as exc:
        write_json(args.output, result_payload("invalid", f"candidate profile timed out: {exc}", artifacts,
                                               checks=checks)); return 0
    except ImportError as exc:
        write_json(args.output, result_payload("resource_wait", f"profile helper unavailable: {exc}", artifacts,
                                               checks=checks)); return 0
    except OSError as exc:
        write_json(args.output, result_payload("invalid", f"candidate profile failed: {exc}", artifacts,
                                               checks=checks)); return 0
    profile_path = root / "profile.json"; write_json(profile_path, profile); artifacts.append(str(profile_path))
    for payload in (profile_payload, counter_payload):
        try:
            payload_result = json.loads(payload.read_text())
        except (OSError, TypeError, ValueError):
            continue
        profile_reason = payload_result.get("reason", "").lower()
        if ("aiter bundle unavailable" in profile_reason
                or "rocm/hip jit runtime not available" in profile_reason):
            write_json(args.output, result_payload(
                "resource_wait", payload_result["reason"], artifacts, checks=checks, profile=profile)); return 0

    def valid_profile_payload(path):
        try:
            data = json.loads(path.read_text())
            rows = data.get("rows", [])
            selected = rows[0].get("selected_bundle") if rows else None
            bundle_counts = data.get("bundle_counts", {})
            return (data.get("status") == "ok" and len(rows) == 1
                    and tuple(rows[0].get("shape", ())) == PROFILE_SHAPE
                    and rows[0].get("contract_ok") and rows[0].get("reference_ok")
                    and rows[0].get("finite") and rows[0].get("inputs_unchanged")
                    and selected in ("flydsl", "hip_flydsl", "flydsl_hipblaslt", "hip_hipblaslt", "aiter", "flydsl_aiter")
                    and bundle_counts.get(selected, 0) > 0)
        except (OSError, TypeError, ValueError):
            return False

    try:
        kernels = json.loads(Path(profile["kernel_summary"]).read_text())
        counter_summary = json.loads(Path(profile["counter_summary"]).read_text())
    except (KeyError, OSError, TypeError, ValueError):
        kernels, counter_summary = {}, {}
    trace_names = {str(x) for x in kernels}
    counter_names = {str(x) for x in counter_summary}
    shared_names = trace_names & counter_names

    def counter_complete(name):
        record = counter_summary.get(name, {})
        return all(record.get("counters", {}).get(counter, {}).get("samples", 0) > 0 for counter in COUNTERS)

    packed = any("packed" in row.get("layouts", ()) for row in cand_correct.get("rows", []))
    preshuffle = any(("mxfp4" in name.lower() and "preshuf" in name.lower())
                     or ("scale" in name.lower() and "shuffle" in name.lower()) for name in trace_names)
    try:
        profile_data = json.loads(profile_payload.read_text())
    except (OSError, TypeError, ValueError):
        profile_data = {}
    declared = (profile_data.get("rows") or [{}])[0].get("selected_bundle")
    lowered = {name: name.lower() for name in shared_names}
    cpp_quant = lambda text: "quantize_mxfp4_dual_kernel" in text
    fly_quant = lambda text: "dual_kernel" in text and not cpp_quant(text)
    fly_gemm = lambda text: "kernel_gemm_4w" in text
    hipblaslt_gemm = lambda text: "hipblaslt" in text or "cijk_" in text
    aiter_gemm = lambda text: "gemm_a4w4" in text or AITER_KERNEL_54.lower() in text
    if declared == "flydsl":
        quant_match, gemm_match = fly_quant, fly_gemm
        cross_backend = lambda text: cpp_quant(text) or aiter_gemm(text) or hipblaslt_gemm(text)
    elif declared == "hip_flydsl":
        quant_match, gemm_match = cpp_quant, fly_gemm
        cross_backend = lambda text: fly_quant(text) or aiter_gemm(text) or hipblaslt_gemm(text)
    elif declared == "flydsl_hipblaslt":
        quant_match, gemm_match = fly_quant, hipblaslt_gemm
        cross_backend = lambda text: cpp_quant(text) or fly_gemm(text) or aiter_gemm(text)
    elif declared == "hip_hipblaslt":
        quant_match, gemm_match = cpp_quant, hipblaslt_gemm
        cross_backend = lambda text: fly_quant(text) or fly_gemm(text) or aiter_gemm(text)
    elif declared == "aiter":
        quant_match, gemm_match = cpp_quant, aiter_gemm
        cross_backend = lambda text: fly_quant(text) or fly_gemm(text) or hipblaslt_gemm(text)
    elif declared == "flydsl_aiter":
        quant_match, gemm_match = fly_quant, aiter_gemm
        cross_backend = lambda text: cpp_quant(text) or fly_gemm(text) or hipblaslt_gemm(text)
    else:
        quant_match = gemm_match = lambda _text: False
        cross_backend = lambda _text: True
    quant_names = {name for name, text in lowered.items() if quant_match(text) and counter_complete(name)}
    gemm_names = {name for name, text in lowered.items() if gemm_match(text) and counter_complete(name)}
    forbidden_backend = any(cross_backend(name.lower()) for name in trace_names | counter_names)
    shuffle_ok = (declared != "flydsl_aiter" or (
        any("shuffle" in name.lower() and "scale" in name.lower() for name in trace_names)
        and any("shuffle" in name.lower() and "weight" in name.lower() for name in trace_names)))
    layout_ok = declared == "flydsl_aiter" or not (packed and preshuffle)
    profile_ok = (profile.get("status") == "ok" and profile.get("analysis_status") == "ok"
                  and profile.get("counter_profile", {}).get("status") == "ok"
                  and valid_profile_payload(profile_payload) and valid_profile_payload(counter_payload)
                  and quant_names and gemm_names and shuffle_ok and not forbidden_backend and layout_ok)
    checks.append({"name": "quant_and_gemm_profile", "passed": bool(profile_ok)})
    if not profile_ok:
        write_json(args.output, result_payload("invalid", "profile lacks matching quant/GEMM evidence",
                                               artifacts, checks=checks, profile=profile)); return 0

    bundle_latency_table, bundle_unavailable = {}, {}
    for shape in (item for item in SHAPES if item[4]):
        key = "x".join(str(x) for x in shape[1:4])
        observations = {}
        for block in timed_blocks:
            for result in block[1:3]:
                row = next(x for x in result["rows"] if tuple(x["shape"]) == shape[1:4])
                for bundle, timing in row.get("bundle_timings", {}).items():
                    observations.setdefault(bundle, []).append(timing["latency_ms"])
        bundle_latency_table[key] = {name: statistics.median(values)
                                     for name, values in observations.items()}
        shape_unavailable = next((row.get("bundle_unavailable", {})
                                  for block in timed_blocks for result in block[1:3]
                                  for row in result["rows"] if tuple(row["shape"]) == shape[1:4]), {})
        if shape_unavailable:
            bundle_unavailable[key] = shape_unavailable

    oracle_block_scores = []
    for block in timed_blocks:
        baseline_a, baseline_b = weighted(block[0])[0], weighted(block[3])[0]
        candidate_oracles = []
        for result in block[1:3]:
            rows = {tuple(row["shape"]): row for row in result["rows"]}
            candidate_oracles.append(sum(
                shape[4] * min(timing["latency_ms"]
                               for timing in rows[shape[1:4]]["bundle_timings"].values())
                for shape in SHAPES if shape[4]))
        oracle_block_scores.append(math.exp((math.log(baseline_a / candidate_oracles[0])
                                             + math.log(baseline_b / candidate_oracles[1])) / 2))
    bundle_oracle_speedup = statistics.median(oracle_block_scores)
    metrics = {**timing_metrics, "weighted_speedup": score,
               "bundle_latency_ms": bundle_latency_table,
               "bundle_unavailable": bundle_unavailable,
               "bundle_oracle_speedup": bundle_oracle_speedup,
               "bundle_oracle_block_speedups": oracle_block_scores,
               "timed_shapes": 5, "correctness_shapes": 15, "total_p0_weight": 190}
    write_json(args.output, result_payload(
        "ok", f"15 dimensions passed; median ABBA-block joint speedup={score:.4f}", artifacts,
        score=score, metrics=metrics, checks=checks,
        profile={"status": "ok", "metrics": profile.get("metrics", {}),
                 "declared_bundle": declared, "exact_kernels": sorted(trace_names),
                 "quant_kernels": sorted(quant_names), "gemm_kernels": sorted(gemm_names)},
    ))
    baseline_tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
