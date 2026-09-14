"""Five-kernel FlyDSL RMSNorm backward seed baseline for gfx950."""

import functools
import math
import re
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr.vector import ReductionOp, full

BACKEND_METADATA = {
    "backend": "flydsl_mlir",
    "op_name": "rmsnorm_bwd",
    "source_kind": "flydsl_mlir",
    "baseline_variant": "seed3_rowwise_dx_atomic_binned_dweight",
}
CODEGEN_METADATA = {
    "template_id": "rmsnorm_bwd_rowwise_dx_atomic_binned_dweight_v1",
    "mutation_family": "baseline_seed",
    "baseline_variant": "seed3_rowwise_dx_atomic_binned_dweight",
}
FLYDSL_BUILD_SPEC = {
    "schema": "autokernel.flydsl.build-spec/v2",
    "mode": "probe",
    "entrypoint": "compile_probe",
}

_ATTR_PATTERN = re.compile(r"^AUTOKERNEL_(\w+)\s*=\s*(\d+)\s*$", re.MULTILINE)
_COMPILED: dict[tuple[object, ...], object] = {}
_BLOCK_THREADS = 256
_COLUMN_TILE = 256
_ROW_TILE = 64
_WORKSPACE_BINS = 8
_WARP_SIZE = 64


@functools.cache
def _baked_attrs() -> dict[str, int]:
    source = Path(__file__).with_name("kernel.flydsl")
    if not source.is_file():
        return {}
    return {name.lower(): int(value) for name, value in _ATTR_PATTERN.findall(source.read_text())}


def _attr(name: str, default: int) -> int:
    return _baked_attrs().get(name, default)


def render_flydsl(attrs: dict[str, int]) -> str:
    values = {
        "block_rows": int(attrs.get("block_rows", 1)),
        "vector_width": int(attrs.get("vector_width", 1)),
        "waves_per_eu": int(attrs.get("waves_per_eu", 4)),
        "pipeline_depth": int(attrs.get("pipeline_depth", 1)),
    }
    limits = {
        "block_rows": {1, 2, 4, 8, 16},
        "vector_width": {1, 2, 4, 8},
        "waves_per_eu": set(range(1, 9)),
        "pipeline_depth": {1, 2, 3, 4},
    }
    for name, value in values.items():
        if value not in limits[name]:
            raise ValueError(f"unsupported {name}={value}")
    markers = "\n".join(f"AUTOKERNEL_{name.upper()} = {value}" for name, value in values.items())
    source = _ATTR_PATTERN.sub("", Path(__file__).read_text()).rstrip()
    return source + "\n\n# Auto-kernel compile-time attributes.\n" + markers + "\n"


def render_mlir(attrs: dict[str, int], stage: str) -> str:
    values = {
        "block_rows": int(attrs.get("block_rows", 1)),
        "vector_width": int(attrs.get("vector_width", 1)),
        "waves_per_eu": int(attrs.get("waves_per_eu", 4)),
        "pipeline_depth": int(attrs.get("pipeline_depth", 1)),
    }
    rendered = ",\n  ".join(f"autokernel.{name} = {value} : i64" for name, value in values.items())
    return f"""// Five-kernel RMSNorm backward lowering intent.
// stage: {stage}
// topology: rowwise dx + direct-small dweight or zero + atomic-binned + finalize
module attributes {{
  {rendered}
}} {{
}}
"""


def _elem_type(dtype_str: str):
    if dtype_str == "f32":
        return fx.Float32
    if dtype_str == "bf16":
        return fx.BFloat16
    raise ValueError(f"unsupported dtype: {dtype_str}")


def _load_scalar(copy_atom, elem_type, tensor, index):
    registers = fx.make_rmem_tensor(1, elem_type)
    fx.copy_atom_call(copy_atom, fx.slice(tensor, (None, index)), registers)
    return fx.memref_load_vec(registers)[0]


def _store_scalar(copy_atom, elem_type, tensor, index, value):
    registers = fx.make_rmem_tensor(1, elem_type)
    fx.memref_store_vec(full(1, elem_type(value), elem_type), registers)
    fx.copy_atom_call(copy_atom, registers, fx.slice(tensor, (None, index)))


def _load_vector(copy_atom, width, elem_type, tensor, index):
    registers = fx.make_rmem_tensor(width, elem_type)
    fx.copy_atom_call(copy_atom, fx.slice(tensor, (None, index)), registers)
    return fx.memref_load_vec(registers)


def _store_vector(copy_atom, width, elem_type, tensor, index, value):
    registers = fx.make_rmem_tensor(width, elem_type)
    fx.memref_store_vec(value, registers)
    fx.copy_atom_call(copy_atom, registers, fx.slice(tensor, (None, index)))


def _build_rmsnorm_bwd(rows: int, hidden: int, dtype_str: str):
    elem_type = _elem_type(dtype_str)
    elem_bits = 32 if dtype_str == "f32" else 16
    vec_width = 8 if dtype_str == "bf16" else 1
    dx_threads = min(_BLOCK_THREADS, hidden // vec_width) if dtype_str == "bf16" else _BLOCK_THREADS
    reduction_slots = dx_threads // _WARP_SIZE
    column_tiles = math.ceil(hidden / _COLUMN_TILE)
    row_tiles = math.ceil(rows / _ROW_TILE)

    @fx.struct
    class SharedStorage:
        partials: fx.Array[fx.Float32, reduction_slots, 16]

    @flyc.kernel
    def rmsnorm_dx_kernel(
        X: fx.Tensor,
        Weight: fx.Tensor,
        Grad: fx.Tensor,
        Rsigma: fx.Tensor,
        Dx: fx.Tensor,
    ):
        row = fx.block_idx.x
        tid = fx.thread_idx.x
        zero = fx.Float32(0.0)
        fastmath = arith.FastMathFlags.fast
        shared = fx.SharedAllocator().allocate(SharedStorage).peek()
        partials = shared.partials.view(fx.make_layout(reduction_slots, 1))

        def wave_sum(value):
            result = value
            for shift_exp in range_constexpr(int(math.log2(_WARP_SIZE))):
                offset = _WARP_SIZE // (2 << shift_exp)
                result = result.addf(result.shuffle_xor(offset, _WARP_SIZE), fastmath=fastmath)
            return result

        def block_sum(value):
            lane = tid % _WARP_SIZE
            wave = tid // _WARP_SIZE
            result = wave_sum(value)
            if lane == 0:
                fx.memref_store(result, partials, wave)
            gpu.barrier()
            if wave == 0:
                valid = lane < reduction_slots
                safe_lane = valid.select(lane, 0)
                partial = fx.memref_load(partials, safe_lane)
                result = wave_sum(valid.select(partial, zero))
                if lane == 0:
                    fx.memref_store(result, partials, 0)
            gpu.barrier()
            return fx.memref_load(partials, 0)

        x_buffer = fx.rocdl.make_buffer_tensor(X)
        grad_buffer = fx.rocdl.make_buffer_tensor(Grad)
        weight_buffer = fx.rocdl.make_buffer_tensor(Weight)
        rsigma_buffer = fx.rocdl.make_buffer_tensor(Rsigma)
        dx_buffer = fx.rocdl.make_buffer_tensor(Dx)
        row_x = fx.slice(x_buffer, (row, None))
        row_grad = fx.slice(grad_buffer, (row, None))
        row_dx = fx.slice(dx_buffer, (row, None))
        rsigma_div = fx.logical_divide(rsigma_buffer, fx.make_layout(1, 1))
        rsigma_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
        inv_rms = _load_scalar(rsigma_copy, fx.Float32, rsigma_div, row)

        if const_expr(dtype_str == "bf16"):
            layout = fx.make_layout(vec_width, 1)
            x_div = fx.logical_divide(row_x, layout)
            grad_div = fx.logical_divide(row_grad, layout)
            weight_div = fx.logical_divide(weight_buffer, layout)
            dx_div = fx.logical_divide(row_dx, layout)
            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_bits)
            local_dot = zero
            for base in range_constexpr(0, hidden // vec_width, dx_threads):
                index = tid + base
                x = _load_vector(copy_atom, vec_width, elem_type, x_div, index).to(fx.Float32)
                grad = _load_vector(copy_atom, vec_width, elem_type, grad_div, index).to(fx.Float32)
                weight = _load_vector(copy_atom, vec_width, elem_type, weight_div, index).to(fx.Float32)
                local_dot += (x * grad * weight).reduce(ReductionOp.ADD, fastmath=fastmath)
            correction = block_sum(local_dot) * inv_rms * inv_rms / float(hidden)
            for base in range_constexpr(0, hidden // vec_width, dx_threads):
                index = tid + base
                x = _load_vector(copy_atom, vec_width, elem_type, x_div, index).to(fx.Float32)
                grad = _load_vector(copy_atom, vec_width, elem_type, grad_div, index).to(fx.Float32)
                weight = _load_vector(copy_atom, vec_width, elem_type, weight_div, index).to(fx.Float32)
                dx = inv_rms * (grad * weight - x * correction)
                _store_vector(copy_atom, vec_width, elem_type, dx_div, index, dx.to(elem_type))
        else:
            layout = fx.make_layout(1, 1)
            x_div = fx.logical_divide(row_x, layout)
            grad_div = fx.logical_divide(row_grad, layout)
            weight_div = fx.logical_divide(weight_buffer, layout)
            dx_div = fx.logical_divide(row_dx, layout)
            copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
            local_dot = zero
            for base in range_constexpr(0, hidden, _BLOCK_THREADS):
                index = tid + base
                valid = index < hidden
                safe_index = valid.select(index, 0)
                x = _load_scalar(copy_atom, elem_type, x_div, safe_index)
                grad = _load_scalar(copy_atom, elem_type, grad_div, safe_index)
                weight = _load_scalar(copy_atom, elem_type, weight_div, safe_index)
                local_dot += valid.select(x * grad * weight, zero)
            correction = block_sum(local_dot) * inv_rms * inv_rms / float(hidden)
            for base in range_constexpr(0, hidden, _BLOCK_THREADS):
                index = tid + base
                if index < hidden:
                    x = _load_scalar(copy_atom, elem_type, x_div, index)
                    grad = _load_scalar(copy_atom, elem_type, grad_div, index)
                    weight = _load_scalar(copy_atom, elem_type, weight_div, index)
                    _store_scalar(copy_atom, elem_type, dx_div, index, inv_rms * (grad * weight - x * correction))

    @flyc.kernel
    def dweight_direct_small(
        X: fx.Tensor,
        Grad: fx.Tensor,
        Rsigma: fx.Tensor,
        Dweight: fx.Tensor,
    ):
        column = fx.block_idx.x * _COLUMN_TILE + fx.thread_idx.x
        if column < hidden:
            x_buffer = fx.rocdl.make_buffer_tensor(X)
            grad_buffer = fx.rocdl.make_buffer_tensor(Grad)
            rsigma_buffer = fx.rocdl.make_buffer_tensor(Rsigma)
            dweight_buffer = fx.rocdl.make_buffer_tensor(Dweight)
            scalar_layout = fx.make_layout(1, 1)
            rsigma_div = fx.logical_divide(rsigma_buffer, scalar_layout)
            dweight_div = fx.logical_divide(dweight_buffer, scalar_layout)
            elem_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy32b() if elem_bits == 32 else fx.rocdl.BufferCopy16b(), elem_bits
            )
            f32_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
            accumulator = fx.Float32(0.0)
            for row in range_constexpr(_ROW_TILE):
                if row < rows:
                    row_x = fx.slice(x_buffer, (row, None))
                    row_grad = fx.slice(grad_buffer, (row, None))
                    x_div = fx.logical_divide(row_x, scalar_layout)
                    grad_div = fx.logical_divide(row_grad, scalar_layout)
                    x = _load_scalar(elem_copy, elem_type, x_div, column)
                    grad = _load_scalar(elem_copy, elem_type, grad_div, column)
                    inv_rms = _load_scalar(f32_copy, fx.Float32, rsigma_div, row)
                    if const_expr(dtype_str == "bf16"):
                        x = x.to(fx.Float32)
                        grad = grad.to(fx.Float32)
                    accumulator += grad * x * inv_rms
            output = accumulator if dtype_str == "f32" else accumulator.to(elem_type)
            _store_scalar(elem_copy, elem_type, dweight_div, column, output)

    @flyc.kernel
    def workspace_zero(Workspace: fx.Tensor):
        column = fx.block_idx.x * _COLUMN_TILE + fx.thread_idx.x
        if column < hidden:
            workspace_buffer = fx.rocdl.make_buffer_tensor(Workspace)
            scalar_layout = fx.make_layout(1, 1)
            f32_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
            for bin_index in range_constexpr(_WORKSPACE_BINS):
                workspace_row = fx.slice(workspace_buffer, (bin_index, None))
                workspace_div = fx.logical_divide(workspace_row, scalar_layout)
                _store_scalar(f32_copy, fx.Float32, workspace_div, column, fx.Float32(0.0))

    @flyc.kernel
    def dweight_atomic_binned(
        X: fx.Tensor,
        Grad: fx.Tensor,
        Rsigma: fx.Tensor,
        Workspace: fx.Tensor,
    ):
        block = fx.block_idx.x
        row_tile = block // column_tiles
        column = (block % column_tiles) * _COLUMN_TILE + fx.thread_idx.x
        if column < hidden:
            x_buffer = fx.rocdl.make_buffer_tensor(X)
            grad_buffer = fx.rocdl.make_buffer_tensor(Grad)
            rsigma_buffer = fx.rocdl.make_buffer_tensor(Rsigma)
            workspace_buffer = fx.rocdl.make_buffer_tensor(Workspace)
            scalar_layout = fx.make_layout(1, 1)
            rsigma_div = fx.logical_divide(rsigma_buffer, scalar_layout)
            elem_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy32b() if elem_bits == 32 else fx.rocdl.BufferCopy16b(), elem_bits
            )
            f32_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
            accumulator = fx.Float32(0.0)
            row_start = row_tile * _ROW_TILE
            for row_offset in range_constexpr(_ROW_TILE):
                row = row_start + row_offset
                if row < rows:
                    row_x = fx.slice(x_buffer, (row, None))
                    row_grad = fx.slice(grad_buffer, (row, None))
                    x_div = fx.logical_divide(row_x, scalar_layout)
                    grad_div = fx.logical_divide(row_grad, scalar_layout)
                    x = _load_scalar(elem_copy, elem_type, x_div, column)
                    grad = _load_scalar(elem_copy, elem_type, grad_div, column)
                    inv_rms = _load_scalar(f32_copy, fx.Float32, rsigma_div, row)
                    if const_expr(dtype_str == "bf16"):
                        x = x.to(fx.Float32)
                        grad = grad.to(fx.Float32)
                    accumulator += grad * x * inv_rms
            workspace_row = fx.slice(workspace_buffer, (row_tile % _WORKSPACE_BINS, None))
            workspace_div = fx.logical_divide(workspace_row, scalar_layout)
            atomic_atom = fx.make_copy_atom(
                fx.UniversalAtomic(
                    fx.AtomicOp.Add, fx.Float32, syncscope=fx.rocdl.SyncScope.Agent
                ),
                fx.Float32,
            )
            atomic_value = fx.make_rmem_tensor(1, fx.Float32)
            fx.memref_store_vec(full(1, accumulator, fx.Float32), atomic_value)
            fx.copy_atom_call(atomic_atom, atomic_value, fx.slice(workspace_div, (None, column)))

    @flyc.kernel
    def dweight_finalize(
        Workspace: fx.Tensor,
        Dweight: fx.Tensor,
    ):
        column = fx.block_idx.x * _COLUMN_TILE + fx.thread_idx.x
        if column < hidden:
            workspace_buffer = fx.rocdl.make_buffer_tensor(Workspace)
            dweight_buffer = fx.rocdl.make_buffer_tensor(Dweight)
            scalar_layout = fx.make_layout(1, 1)
            dweight_div = fx.logical_divide(dweight_buffer, scalar_layout)
            dweight_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy32b() if elem_bits == 32 else fx.rocdl.BufferCopy16b(), elem_bits
            )
            f32_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
            accumulator = fx.Float32(0.0)
            for bin_index in range_constexpr(_WORKSPACE_BINS):
                workspace_row = fx.slice(workspace_buffer, (bin_index, None))
                workspace_div = fx.logical_divide(workspace_row, scalar_layout)
                accumulator += _load_scalar(f32_copy, fx.Float32, workspace_div, column)
            output = accumulator if dtype_str == "f32" else accumulator.to(elem_type)
            _store_scalar(dweight_copy, elem_type, dweight_div, column, output)

    @flyc.jit
    def launch(
        X: fx.Tensor,
        Weight: fx.Tensor,
        Grad: fx.Tensor,
        Rsigma: fx.Tensor,
        Dx: fx.Tensor,
        Dweight: fx.Tensor,
        Workspace: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008 - FlyDSL launch signature
    ):
        rmsnorm_dx_kernel(X, Weight, Grad, Rsigma, Dx).launch(
            grid=(rows, 1, 1), block=(dx_threads, 1, 1), stream=stream
        )
        if rows <= _ROW_TILE:
            dweight_direct_small(X, Grad, Rsigma, Dweight).launch(
                grid=(column_tiles, 1, 1),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
            )
        else:
            workspace_zero(Workspace).launch(
                grid=(column_tiles, 1, 1),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
            )
            dweight_atomic_binned(X, Grad, Rsigma, Workspace).launch(
                grid=(row_tiles * column_tiles, 1, 1),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
            )
            dweight_finalize(Workspace, Dweight).launch(
                grid=(column_tiles, 1, 1),
                block=(_BLOCK_THREADS, 1, 1),
                stream=stream,
            )

    return launch


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "f32"
    if dtype == torch.bfloat16:
        return "bf16"
    raise TypeError(f"unsupported dtype: {dtype}")


def _dispatch(x, weight, grad_out, rsigma):
    hidden = int(weight.numel())
    rows = int(x.numel() // hidden)
    if x.shape != grad_out.shape or x.dtype != weight.dtype or x.dtype != grad_out.dtype:
        raise ValueError("x, weight, and grad_out must have compatible shapes and matching dtypes")
    if not x.is_cuda:
        x_f = x.float().view(rows, hidden)
        grad_f = grad_out.float().view(rows, hidden)
        inv_rms = rsigma.float().view(rows, 1)
        weighted_grad = grad_f * weight.float()
        dot = (weighted_grad * x_f).sum(dim=1, keepdim=True)
        dx = weighted_grad * inv_rms - x_f * inv_rms.pow(3) * dot / hidden
        dweight = (grad_f * x_f * inv_rms).sum(dim=0)
        return dx.to(x.dtype).view_as(x), dweight.to(weight.dtype)

    x = x.contiguous().view(rows, hidden)
    weight = weight.contiguous().view(hidden)
    grad_out = grad_out.contiguous().view(rows, hidden)
    rsigma = rsigma.contiguous().float().view(rows)
    dx = torch.empty_like(x)
    dweight = torch.empty_like(weight)
    workspace = torch.empty(
        (_WORKSPACE_BINS, hidden) if rows > _ROW_TILE else (0,),
        device=x.device,
        dtype=torch.float32,
    )
    dtype_str = _dtype_name(x.dtype)
    waves_per_eu = _attr("waves_per_eu", 4)
    key = (rows, hidden, dtype_str, waves_per_eu)
    args = (x, weight, grad_out, rsigma, dx, dweight, workspace, torch.cuda.current_stream())
    compiled = _COMPILED.get(key)
    if compiled is None:
        compiled = flyc.compile[{"waves_per_eu": waves_per_eu}](_build_rmsnorm_bwd(rows, hidden, dtype_str), *args)
        _COMPILED[key] = compiled
    compiled(*args)
    return dx.view_as(x), dweight


def compile_probe(*, candidate_id: str) -> None:
    del candidate_id
    for rows, hidden, dtype in (
        (4, 16, torch.float32),
        (64, 1024, torch.bfloat16),
        (4096, 4096, torch.bfloat16),
    ):
        x = torch.zeros((rows, hidden), dtype=dtype, device="cuda")
        weight = torch.ones(hidden, dtype=dtype, device="cuda")
        grad_out = torch.zeros_like(x)
        rsigma = torch.ones(rows, dtype=torch.float32, device="cuda")
        _dispatch(x, weight, grad_out, rsigma)
    torch.cuda.synchronize()


def run(x, weight, grad_out, rsigma):
    return _dispatch(x, weight, grad_out, rsigma)
