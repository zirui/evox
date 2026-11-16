"""A bounded gfx950 execution-plan checker and HIP emitter, not a formal verifier."""
from __future__ import annotations

import ast
import json
import operator
from collections import Counter
from functools import lru_cache
from pathlib import Path

CONTRACT = "bf16_nt_128_512_512_v0"
# Each frozen task binds its logical problem separately from the aligned kernel.
CONTRACTS = {
    CONTRACT: ((128, 512, 512), (128, 512, 512)),
    "bf16_nt_8192_576_7168_v1": ((8192, 576, 7168), (8192, 576, 7168)),
    "bf16_nt_4096_6144_4096_holdout_v1": ((4096, 6144, 4096), (4096, 6144, 4096)),
    "bf16_nt_127_511_511_padded_v1": ((127, 511, 511), (128, 512, 512)),
    "bf16_nt_127_129_127_padded_v1": ((127, 129, 127), (128, 512, 512)),
    "bf16_nt_8191_575_7167_padded_v1": ((8191, 575, 7167), (8192, 576, 7168)),
    "bf16_nt_4095_6143_4095_padded_v1": ((4095, 6143, 4095), (4096, 6144, 4096)),
}
OPCODE = "v_mfma_f32_16x16x32_bf16"
MAPS = {"a_row", "a_k", "b_row", "b_k", "a_copy", "b_copy", "a_read", "b_read", "c_row", "c_col"}
OPS = {"load_a", "load_b", "wait_vmem", "store_a", "store_b", "wait_lds", "barrier_publish", "read_a", "read_b", "mfma", "barrier_retire"}
ARITH = {ast.Add: (operator.add, "+"), ast.Sub: (operator.sub, "-"), ast.Mult: (operator.mul, "*"), ast.FloorDiv: (operator.floordiv, "/"), ast.Mod: (operator.mod, "%")}


def require(condition, code, detail):
    if not condition:
        raise ValueError(f"{code}: {detail}")


def keys(obj, expected, where):
    require(type(obj) is dict and set(obj) == set(expected), "schema", where)


@lru_cache(maxsize=128)
def expression(text):
    require(type(text) is str and 0 < len(text) <= 200, "expression", "length/type")
    try:
        node = ast.parse(text, mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("expression: invalid syntax") from exc
    nodes = list(ast.walk(node))
    require(len(nodes) <= 64, "expression", "too many nodes")
    for item in nodes:
        if isinstance(item, ast.Constant):
            require(type(item.value) is int and 0 <= item.value <= 65536, "expression", "constant")
        elif isinstance(item, ast.Name):
            require(item.id in {"t", "w", "l", "j", "q"}, "expression", "unknown variable")
        elif isinstance(item, ast.BinOp):
            require(type(item.op) in ARITH, "expression", "operator")
            if isinstance(item.op, (ast.FloorDiv, ast.Mod)):
                require(isinstance(item.right, ast.Constant) and type(item.right.value) is int and item.right.value > 0, "expression", "divisor must be positive constant")
        else:
            require(type(item) in {*ARITH, ast.Load}, "expression", "unsupported syntax")
    return node


def evaluate(node, env):
    if isinstance(node, ast.Constant):
        result = node.value
    elif isinstance(node, ast.Name):
        result = env[node.id]
    else:
        result = ARITH[type(node.op)][0](evaluate(node.left, env), evaluate(node.right, env))
    require(0 <= result < 2**32, "integer_range", "negative/overflowing intermediate")
    return result


def render(node):
    if isinstance(node, ast.Constant):
        return str(node.value) + "u"
    if isinstance(node, ast.Name):
        return node.id
    return f"({render(node.left)} {ARITH[type(node.op)][1]} {render(node.right)})"


def read_plan(path):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, "schema", f"duplicate key {key}")
            out[key] = value
        return out
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def check(plan):
    keys(plan, {"schema_version", "contract", "target", "wave_size", "column_tiles", "block", "grid", "lds", "operand", "accumulator", "mfma", "maps", "loop", "output"}, "plan")
    require(type(plan["contract"]) is str and plan["contract"] in CONTRACTS, "unsupported_contract", "shape")
    logical_shape, (M, N, K) = CONTRACTS[plan["contract"]]
    require(all(0 < x <= y for x, y in zip(logical_shape, (M,N,K))), "unsupported_contract", "logical/kernel shape")
    columns = plan["column_tiles"]
    require(type(columns) is int and columns in (1, 2, 4) and N % (16*columns) == 0, "unsupported_column_tiles", str(columns))
    require(2 * max(M*K, N*K, M*N) < 2**32, "integer_range", "global byte extent")
    # JSON's distinct bool/number types must not compare equal in a frozen contract.
    expected = {
        "schema_version": 3, "contract": plan["contract"], "target": "gfx950", "wave_size": 64,
        "block": [128, 1, 1], "grid": [N//(16*columns), M//32, 1],
        "operand": {"register_class": "vgpr", "words": 4, "packing": "bf16_lohi"},
        "accumulator": {"register_class": "vgpr", "words": 4, "dtype": "f32", "init_bits": 0},
        "mfma": {"opcode": OPCODE, "controls": [0, 0, 0]},
        "output": {"dtype": "bf16", "rounding": "rne", "mode": "overwrite"},
    }
    for key, value in expected.items():
        require(json.dumps(plan[key], sort_keys=True) == json.dumps(value, sort_keys=True), "unsupported_contract", key)
    keys(plan["lds"], {"A", "B"}, "LDS slots")
    occupied = set()
    for slot, extent in (("A", 2048), ("B", 1024*columns)):
        desc = plan["lds"][slot]
        keys(desc, {"base", "bytes"}, slot)
        require(type(desc["base"]) is int and type(desc["bytes"]) is int, "schema", "LDS integers")
        require(desc["bytes"] == extent and desc["base"] >= 0 and desc["base"] % 16 == 0, "lds_layout", slot)
        addresses = set(range(desc["base"], desc["base"] + extent))
        require(desc["base"] + extent <= 8192 and not occupied.intersection(addresses), "lds_overlap_or_budget", slot)
        occupied.update(addresses)
    keys(plan["maps"], MAPS, "maps")
    parsed = {key: expression(text) for key, text in plan["maps"].items()}
    # Local maps are independent of grid origin and iteration. Global addresses
    # compose these bounded coordinates with the frozen strides and K step.
    for name, node in parsed.items():
        names = {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}
        require("q" not in names and (name.startswith("c_") or "j" not in names), "expression", name)
    loop = plan["loop"]
    keys(loop, {"iterations", "partitions", "carry", "read_generation", "body"}, "loop")
    require(type(loop["iterations"]) is int and loop["iterations"] == K//32 and loop["carry"] == "acc", "loop_carry", "fixed contraction")
    parts = loop["partitions"]
    require(type(parts) is int and parts in (1, 2, 4) and (K//32) % parts == 0, "unsupported_partitions", str(parts))
    generation = expression(loop["read_generation"])
    require(type(loop["body"]) is list and 1 <= len(loop["body"]) <= 32, "schema", "body")
    ids = set()
    counts = Counter()
    for item in loop["body"]:
        keys(item, {"id", "op"}, "operation")
        require(type(item["id"]) is str and item["id"].isidentifier() and item["id"] not in ids, "schema", "operation id")
        require(type(item["op"]) is str and item["op"] in OPS, "unsupported_operation", str(item["op"]))
        ids.add(item["id"])
        counts[item["op"]] += 1
    for op in {"load_a", "load_b", "store_a", "store_b", "read_a", "read_b", "mfma"}:
        require(counts[op] == 1, "operation_count", op)
    require(counts["barrier_publish"] <= 1 and counts["barrier_retire"] <= 1, "barrier_epoch", "duplicates")

    lanes = []
    owners = set()
    for t in range(128):
        env = {"t": t, "w": t // 64, "l": t % 64, "j": 0, "q": 0}
        maps = {name: evaluate(node, env) for name, node in parsed.items() if not name.startswith("c_")}
        for prefix, rows in (("a", 32), ("b", 16)):
            if prefix == "a" or env["w"] == 0:
                require(maps[prefix + "_row"] < rows and maps[prefix + "_k"] + 8 <= 32 and maps[prefix + "_k"] % 8 == 0, "global_access_interval", f"{prefix}, t={t}")
            for suffix in ("copy", "read"):
                offset = maps[prefix + "_" + suffix]
                require(offset % 16 == 0 and offset + 16 <= (2048 if prefix == "a" else 1024), "lds_access_interval", f"{prefix}_{suffix}, t={t}, [{offset},{offset+16})")
        for j in range(4):
            env["j"] = j
            owner = (evaluate(parsed["c_row"], env), evaluate(parsed["c_col"], env))
            wanted = (16 * env["w"] + 4 * (env["l"] // 16) + j, env["l"] % 16)
            require(owner == wanted, "output_owner_mismatch", f"t={t}, j={j}: {owner} != {wanted}")
            for column in range(columns):
                expanded = (owner[0], owner[1] + 16*column)
                require(expanded not in owners, "output_collision", str(expanded))
                owners.add(expanded)
        lanes.append(maps)
    require(len(owners) == 512*columns, "output_coverage", str(len(owners)))

    memory = {"A": {}, "B": {}}
    retired = True
    # Check each disjoint B/output fragment against the shared, immutable A fragment.
    for step in range(columns * (K//32)):
        column, q = divmod(step, K//32)
        regs = {}
        ready = set()
        pending_vm = set()
        pending_reads = set()
        pending_writes = []
        published = False
        stores = set()
        reads = set()
        mma = False
        for item in loop["body"]:
            op, at = item["op"], f"q={q}, op={item['id']}"
            if op.startswith("load_"):
                prefix = op[-1]
                values = []
                for t, maps in enumerate(lanes):
                    if prefix == "b" and t >= 64:
                        values.append(None)
                    else:
                        values.append([(prefix, maps[prefix + "_row"] + (16*column if prefix == "b" else 0), 32*q + maps[prefix + "_k"] + e) for e in range(8)])
                regs[prefix + "v"] = values
                pending_vm.add(prefix + "v")
            elif op == "wait_vmem":
                ready.update(pending_vm)
                pending_vm.clear()
            elif op.startswith("store_"):
                prefix, slot = op[-1], op[-1].upper()
                require(retired and not published, "premature_reuse", at)
                require(prefix + "v" in ready, "completion_not_established", at)
                for t, maps in enumerate(lanes):
                    if prefix == "b" and t >= 64:
                        continue
                    for e, value in enumerate(regs[prefix + "v"][t]):
                        address = maps[prefix + "_copy"] // 2 + e + (512*column if prefix == "b" else 0)
                        require((slot, address) not in stores, "producer_collision", f"{at}, {slot}:{address}")
                        stores.add((slot, address))
                        pending_writes.append((slot, address, (q, value)))
            elif op == "wait_lds":
                for slot, address, value in pending_writes:
                    memory[slot][address] = value
                pending_writes.clear()
                ready.update(pending_reads)
                pending_reads.clear()
            elif op == "barrier_publish":
                require(not pending_writes and len(stores) == 1536, "publication_not_established", at)
                published, retired = True, False
            elif op.startswith("read_"):
                prefix, slot = op[-1], op[-1].upper()
                require(published and not retired, "publication_not_established", at)
                values = []
                for t, maps in enumerate(lanes):
                    env = {"q": q, "t": t, "w": t//64, "l": t%64, "j": 0}
                    wanted_generation = evaluate(generation, env)
                    require(wanted_generation == q, "stale_generation", at)
                    fragment = []
                    for e in range(8):
                        address = maps[prefix + "_read"] // 2 + e + (512*column if prefix == "b" else 0)
                        value = memory[slot].get(address)
                        require(value is not None and value[0] == q, "stale_generation", f"{at}, {slot}:{address}")
                        fragment.append(value[1])
                    values.append(fragment)
                regs[prefix + "f"] = values
                pending_reads.add(prefix + "f")
                reads.add(prefix)
            elif op == "mfma":
                require({"af", "bf"} <= ready, "completion_not_established", at)
                for t in range(128):
                    w, l = t//64, t%64
                    for prefix in ("a", "b"):
                        row = l % 16 + (16*w if prefix == "a" else 16*column)
                        wanted = [(prefix, row, 32*q + 8*(l//16) + e) for e in range(8)]
                        require(regs[prefix + "f"][t] == wanted, "fragment_map_mismatch", f"{at}, {prefix}, t={t}")
                mma = True
            elif op == "barrier_retire":
                require(published and reads == {"a", "b"} and not pending_reads, "retirement_not_established", at)
                retired = True
        require(mma and retired and not pending_writes and not pending_reads and not pending_vm, "loop_end_obligation", f"q={q}")
    return {
        "status": "checked", "contract": plan["contract"], "shape": [M, N, K], "logical_shape": list(logical_shape), "threads_enumerated": 128,
        "iterations_enumerated": K//32, "partitions": parts, "column_tiles": columns, "output_owners_per_block": 512*columns,
        "lds_bytes": max(d["base"] + d["bytes"] for d in plan["lds"].values()),
        "scope": "fixed-plan addresses, provenance, conservative publication/retirement protocol",
        "formal_proof": "not_implemented", "isa_translation_validation": "not_implemented",
        "hardware_numeric_semantics": "unknown",
    }


def emit(plan):
    checked = check(plan)
    _, (M, N, K) = CONTRACTS[plan["contract"]]
    maps = {name: render(expression(text)) for name, text in plan["maps"].items()}
    a_base, b_base = plan["lds"]["A"]["base"], plan["lds"]["B"]["base"]
    columns = range(plan["column_tiles"])
    operands = ", ".join(f"bv{i}{{}}, bf{i}{{}}" for i in columns)
    accumulators = ", ".join(f"acc{i}{{0.f,0.f,0.f,0.f}}" for i in columns)
    totals = ", ".join(f"total{i}{{0.f,0.f,0.f,0.f}}" for i in columns)
    reduce_parts = "\n    ".join(f"total{i} += acc{i};" for i in columns)
    parts = plan["loop"]["partitions"]
    chunk = (K//32)//parts
    vmem_values = ", ".join(['"+v"(av)'] + [f'"+v"(bv{i})' for i in columns])
    lds_values = ", ".join(['"+v"(af)'] + [f'"+v"(bf{i})' for i in columns])
    code = {
        "load_a": f"av = *reinterpret_cast<const u4*>(A + (m0 + {maps['a_row']})*{K}u + 32u*q + {maps['a_k']});",
        "load_b": "\n    ".join(f"bv{i} = u4{{0,0,0,0}}; if (w == 0) bv{i} = *reinterpret_cast<const u4*>(W + (n0 + {16*i}u + {maps['b_row']})*{K}u + 32u*q + {maps['b_k']});" for i in columns),
        "wait_vmem": f'asm volatile("s_waitcnt vmcnt(0)" : {vmem_values} :: "memory");',
        "store_a": f'asm volatile("ds_write_b128 %0, %1" :: "v"(lds_base + {a_base}u + {maps["a_copy"]}), "v"(av) : "memory");',
        "store_b": "\n    ".join(f'if (w == 0) asm volatile("ds_write_b128 %0, %1" :: "v"(lds_base + {b_base+1024*i}u + {maps["b_copy"]}), "v"(bv{i}) : "memory");' for i in columns),
        # Tied values make register readiness a compiler dependency, not just a memory clobber.
        "wait_lds": f'asm volatile("s_waitcnt lgkmcnt(0)" : {lds_values} :: "memory");',
        "barrier_publish": "__syncthreads();", "barrier_retire": "__syncthreads();",
        "read_a": f'asm volatile("ds_read_b128 %0, %1" : "=&v"(af) : "v"(lds_base + {a_base}u + {maps["a_read"]}) : "memory");',
        "read_b": "\n    ".join(f'asm volatile("ds_read_b128 %0, %1" : "=&v"(bf{i}) : "v"(lds_base + {b_base+1024*i}u + {maps["b_read"]}) : "memory");' for i in columns),
        "mfma": "\n    ".join(f"acc{i} = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(b8, af), __builtin_bit_cast(b8, bf{i}), acc{i}, 0, 0, 0);" for i in columns),
    }
    body = "\n".join(f"    // HEIR {item['id']}\n    {code[item['op']]}" for item in plan["loop"]["body"])
    stores = "\n".join(f'''  u4 acc_bits{i}=__builtin_bit_cast(u4, total{i});
  #pragma unroll
  for (unsigned j=0; j<4u; ++j) {{
    uint32_t bits=acc_bits{i}[j];
    uint16_t result=uint16_t((bits+0x7fffu+((bits>>16u)&1u))>>16u);
    C[(m0+{maps['c_row']})*{N}u+n0+{16*i}u+{maps['c_col']}] = result;
  }}''' for i in columns)
    return f'''#include <hip/hip_runtime.h>
#include <stdint.h>
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx950__)
#error HEIR requires gfx950
#endif
using u4 = uint32_t __attribute__((ext_vector_type(4), may_alias));
using b8 = __bf16 __attribute__((ext_vector_type(8)));
using f4 = float __attribute__((ext_vector_type(4)));
extern "C" __global__ __launch_bounds__(128)
void heir_gemm(const uint16_t* A, const uint16_t* W, uint16_t* C) {{
  __shared__ __align__(16) uint32_t smem[{checked['lds_bytes']//4}];
  const unsigned t=threadIdx.x, w=t/64u, l=t%64u;
  const unsigned m0=blockIdx.y*32u, n0=blockIdx.x*{16*plan['column_tiles']}u;
  const unsigned lds_base=static_cast<unsigned>(reinterpret_cast<uintptr_t>(smem));
  u4 av{{}}, af{{}}, {operands};
  f4 {totals};
  #pragma unroll 1
  for (unsigned part=0; part<{parts}u; ++part) {{
    f4 {accumulators};
    #pragma unroll 1
    for (unsigned q=part*{chunk}u; q<(part+1u)*{chunk}u; ++q) {{
{body}
    }}
    // HEIR ordered FP32 partial reduction
    {reduce_parts}
  }}
{stores}
}}
// Independent single-instruction litmus; output is FP32 to isolate packing.
extern "C" __global__ __launch_bounds__(64)
void heir_mfma(const uint16_t* A, const uint16_t* W, float* C) {{
  const unsigned l=threadIdx.x, r=l%16u, g=l/16u;
  u4 a=*reinterpret_cast<const u4*>(A+r*32u+8u*g);
  u4 b=*reinterpret_cast<const u4*>(W+r*32u+8u*g);
  f4 c=__builtin_amdgcn_mfma_f32_16x16x32_bf16(
    __builtin_bit_cast(b8,a), __builtin_bit_cast(b8,b), f4{{0.f,0.f,0.f,0.f}}, 0,0,0);
  for (unsigned j=0; j<4u; ++j) C[(4u*g+j)*16u+r]=c[j];
}}
'''
