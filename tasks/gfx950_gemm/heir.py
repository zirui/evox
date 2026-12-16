"""A bounded gfx950 execution-plan checker and HIP emitter, not a formal verifier."""
from __future__ import annotations

import ast
import json
import operator
from collections import Counter
from functools import lru_cache
from pathlib import Path

OPCODE = "v_mfma_f32_16x16x32_bf16"
TARGET = {"a_row": "16 * w + l % 16", "b_row": "l % 16", "k": "8 * (l // 16)",
          "c_row": "16 * w + 4 * (l // 16) + j", "c_col": "l % 16"}
ARITH = {ast.Add: (operator.add, "+"), ast.Sub: (operator.sub, "-"), ast.Mult: (operator.mul, "*"), ast.FloorDiv: (operator.floordiv, "/"), ast.Mod: (operator.mod, "%")}


def require(condition, code, detail):
    if not condition:
        raise ValueError(f"{code}: {detail}")


def bf16_rows(buffer, shape, start, count, width, *, op, vector=1, code="buffer_view"):
    """Half-open byte bound of a leading-column view of a packed BF16 allocation."""
    detail = f"op={op} buffer={buffer} shape={shape} start={start} rows={count} width={width} vector={vector}"
    require(type(shape) in (list,tuple) and len(shape)==2
            and all(type(x) is int and x>0 for x in shape), code, detail)
    nr, stride = shape
    require(2*nr*stride < 2**32, "integer_range", detail)
    require(all(type(x) is int for x in (start,count,width,vector)) and 0<=start<nr
            and 0<count<=nr-start and 0<width<=stride, code, detail)
    require(vector in (1,8) and stride%vector==width%vector==0, code, detail)
    return [2*start*stride, 2*((start+count-1)*stride+width)]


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


def check(plan, kernel_shape, buffers=None, *, tile_views=None):
    require(type(plan) is dict and type(plan.get("loop")) is dict, "schema", "plan/loop")
    loop = plan["loop"]
    require(type(loop.get("body")) is list and 1 <= len(loop["body"]) <= 32, "schema", "body")
    require(all(type(x) is dict and type(x.get("op")) is str for x in loop["body"]), "schema", "operation")
    ops = {x["op"] for x in loop["body"]}
    mma_fields = {"column_tiles", "operand", "accumulator", "mfma", "output"} if "mfma" in ops else set()
    keys(plan, {"schema_version", "contract", "target", "wave_size", "block", "grid", "loop"} | mma_fields | ({"lds"} if ops & {"store", "read"} else set()), "plan")
    require(type(plan["contract"]) is str and bool(plan["contract"]), "schema", "contract identity")
    require(type(kernel_shape) in (list, tuple) and len(kernel_shape) in (2, 3) and all(type(x) is int and x > 0 for x in kernel_shape), "unsupported_kernel_shape", "positive integer dimensions")
    if buffers is None:
        require(len(kernel_shape) == 3, "unsupported_kernel_shape", "allocation bindings required")
        M, N, K = kernel_shape
        buffers = {"A": {"shape": [M,K], "access": "read"}, "W": {"shape": [N,K], "access": "read"}, "C": {"shape": [M,N], "access": "write"}}
    for name, desc in buffers.items():
        keys(desc, {"shape", "access"}, "buffer")
        require(name.isidentifier() and desc["access"] in ("read", "write") and len(desc["shape"]) == 2 and all(type(x) is int and x > 0 for x in desc["shape"]), "schema", "buffer binding")
        nr, stride = desc["shape"]
        bf16_rows(name,desc["shape"],0,nr,stride,op="bind")
    M, K = next(desc["shape"] for desc in buffers.values() if desc["access"] == "read")
    block = plan["block"]
    require(type(block) is list and len(block) == 3 and all(type(x) is int for x in block)
            and block[1:] == [1, 1] and block[0] > 0 and block[0] % 64 == 0, "unsupported_block", str(block))
    threads = block[0]
    wave_count = threads//64
    rows, a_bytes = 16*wave_count, 1024*wave_count
    require(wave_count in (1, 2, 4), "unsupported_wave_count", str(wave_count))
    columns = plan.get("column_tiles", 1)
    require(type(columns) is int and columns in (1, 2, 4), "unsupported_column_tiles", str(columns))
    require(M % rows == 0 and K % 32 == 0, "unsupported_kernel_shape", "complete tiles")
    expected = {"schema_version": 6, "target": "gfx950", "wave_size": 64, "grid": [1, M//rows, 1]}
    if "mfma" in ops:
        N = buffers["C"]["shape"][1]
        require(N % (16*columns) == 0, "unsupported_kernel_shape", "complete tiles")
        expected.update(grid=[N//(16*columns), M//rows, 1], operand={"register_class": "vgpr", "words": 4, "packing": "bf16_lohi"},
            accumulator={"register_class": "vgpr", "words": 4, "dtype": "f32", "init_bits": 0},
            mfma={"opcode": OPCODE, "controls": [0, 0, 0]}, output={"dtype": "bf16", "rounding": "rne", "mode": "overwrite"})
    for key, value in expected.items():
        require(json.dumps(plan[key], sort_keys=True) == json.dumps(value, sort_keys=True), "unsupported_contract", key)
    weight_origin = 0
    if tile_views is not None:
        require("mfma" in ops and "global_store" not in ops, "tile_views", "MFMA only")
        require(tuple(buffers) == ("A", "W", "C") and tuple(kernel_shape) == (M, N, K)
                and [d["access"] for d in buffers.values()] == ["read", "read", "write"]
                and buffers["C"]["shape"] == [M, N] and buffers["W"]["shape"][1] == K,
                "tile_views", "packed A/W/C bindings")
        require(type(tile_views) is list and len(tile_views) == M//rows, "tile_views", "one view per block Y")
        for i,view in enumerate(tile_views):
            require(type(view) in (list, tuple) and len(view) == 2 and all(type(x) is int for x in view),
                    "tile_views", f"op=tile[{i}] expected [packed_row, weight_row]")
            bf16_rows("W",buffers["W"]["shape"],view[1],N,K,op=f"tile[{i}].load",vector=8,code="tile_views")
        require(sorted(view[0] for view in tile_views) == list(range(0, M, rows)),
                "tile_views", "packed rows must exactly partition A/C into tiles")
        weight_origin = max(view[1] for view in tile_views)
    lds = plan.get("lds", {})
    keys(lds, {"A", "B"} if lds else set(), "LDS slots")
    occupied = set()
    for slot, desc in lds.items():
        extent = a_bytes if slot == "A" else 1024*columns
        keys(desc, {"base", "bytes"}, slot)
        require(type(desc["base"]) is int and type(desc["bytes"]) is int, "schema", "LDS integers")
        require(desc["bytes"] == extent and desc["base"] >= 0 and desc["base"] % 16 == 0, "lds_layout", slot)
        addresses = set(range(desc["base"], desc["base"] + extent))
        require(desc["base"] + extent <= 8192 and not occupied.intersection(addresses), "lds_overlap_or_budget", slot)
        occupied.update(addresses)
    keys(loop, {"iterations", "body"} | ({"carry", "partitions"} if "mfma" in ops else set()) | ({"read_generation"} if "read" in ops else set()), "loop")
    require(type(loop["iterations"]) is int and loop["iterations"] == K//32 and loop.get("carry") == ("acc" if "mfma" in ops else None), "loop_carry", "fixed K steps")
    parts = loop.get("partitions", 1)
    require(type(parts) is int and parts in (1, 2, 4) and (K//32) % parts == 0, "unsupported_partitions", str(parts))
    generation = expression(loop["read_generation"]) if "read" in ops else None
    fields = {"load": {"buffer", "result", "row", "k", "waves"}, "store": {"slot", "value", "offset", "waves"},
              "read": {"slot", "result", "offset"}, "wait": {"counter"}, "mfma": {"a", "b", "c"},
              "global_store": {"buffer", "value", "row", "k", "waves"}, "barrier_publish": set(), "barrier_retire": set()}
    ids, values, counts, lanes = set(), ({"acc": {"op": "accumulator"}} if "mfma" in ops else {}), Counter(), {}
    for item in loop["body"]:
        op = item["op"]
        require(op in fields, "unsupported_operation", op)
        keys(item, {"id", "op"} | fields[op], "operation")
        require(type(item["id"]) is str and item["id"].isidentifier() and item["id"] not in ids, "schema", "operation id")
        ids.add(item["id"])
        for field in ("value", "a", "b", "c"):
            if field in item:
                require(type(item[field]) is str and item[field] in values, "undefined_value", item["id"])
        if "slot" in item:
            require(type(item["slot"]) is str and item["slot"] in lds, "undefined_slot", item["id"])
        if "waves" in item:
            waves = item["waves"]
            require(type(waves) is list and all(type(w) is int and 0 <= w < wave_count for w in waves) and waves == sorted(set(waves)), "participation", item["id"])
        if "buffer" in item:
            require(type(item["buffer"]) is str and item["buffer"] in buffers, "undefined_buffer", item["id"])
            require(buffers[item["buffer"]]["access"] == ("read" if op == "load" else "write"), "buffer_access", item["id"])
        if op == "store":
            source = values[item["value"]]
            require(source["op"] == "load" and source["buffer"] == ("A" if item["slot"] == "A" else "W")
                    and source["waves"] == item["waves"], "operand_binding", item["id"])
        if op == "global_store":
            source = values[item["value"]]
            require(source["op"] in ("load", "read") and set(item["waves"]) <= set(source.get("waves", range(wave_count))), "operand_binding", item["id"])
        if op == "mfma":
            require(item["c"] == loop["carry"] and all(values[item[arg]]["op"] == "read" and values[item[arg]]["slot"] == slot
                    for arg, slot in (("a", "A"), ("b", "B"))), "operand_binding", item["id"])
        if op == "wait":
            require(item["counter"] in ("vmem", "lds"), "unsupported_counter", item["id"])
        if "result" in item:
            require(type(item["result"]) is str and item["result"].isidentifier() and item["result"] not in values, "value_definition", item["id"])
            values[item["result"]] = item
        counts[op, item.get("buffer", item.get("slot", ""))] += 1
    if "mfma" in ops:
        for op, spaces in (("load", ("A", "W")), ("store", ("A", "B")), ("read", ("A", "B")), ("mfma", ("",))):
            for space in spaces:
                require(counts[op, space] == 1, "operation_count", op + space)
    expanded = set()
    for item in (x for x in loop["body"] if x["op"] == "mfma"):
        read = values[item["b"]]
        store = next(x for x in loop["body"] if x["op"] == "store" and x["slot"] == read["slot"])
        expanded.update((read["id"], store["id"], values[store["value"]]["id"]))
    column_buffers = {x["buffer"] for x in loop["body"] if x["op"] == "load" and x["id"] in expanded}
    for item in loop["body"]:
        parsed = {field: expression(item[field]) for field in ("row", "k", "offset") if field in item}
        for node in parsed.values():
            require(not {x.id for x in ast.walk(node) if isinstance(x, ast.Name)} & {"q", "j"}, "expression", item["id"])
        lanes[item["id"]] = [{field: evaluate(node, {"t": t, "w": t//64, "l": t%64}) for field, node in parsed.items()} for t in range(threads)]
        for t, address in enumerate(lanes[item["id"]]):
            if "buffer" in item and t//64 in item["waves"]:
                nr, nk = buffers[item["buffer"]]["shape"]
                extent = 16 if item["id"] in expanded else rows
                origin = weight_origin + 16*columns*plan["grid"][0]-16 if item["id"] in expanded else rows*(plan["grid"][1]-1)
                require(address["row"] < extent and origin+address["row"] < nr and address["k"]+8 <= 32 and address["k"]%8 == 0 and nk%8 == 0 and 32*(loop["iterations"]-1)+address["k"]+8 <= nk, "global_access_interval", item["id"])
            if "offset" in address:
                require(address["offset"] % 16 == 0 and address["offset"] + 16 <= (a_bytes if item["slot"] == "A" else 1024), "lds_access_interval", item["id"])
    require(counts["barrier_publish", ""] <= 1 and counts["barrier_retire", ""] <= 1, "barrier_epoch", "duplicates")
    readers = [item for item in loop["body"] if item["op"] == "read"]
    memory, retired = {slot: {} for slot in lds}, True
    written = {name: {} for name, desc in buffers.items() if desc["access"] == "write" and not ("mfma" in ops and name == "C")}
    for step in range(columns * (K//32)):
        column, q = divmod(step, K//32)
        needed = {(r["slot"], a["offset"]//2 + e + (512*column if r["id"] in expanded else 0))
                  for r in readers for a in lanes[r["id"]] for e in range(8)}
        regs, ready, pending = {}, set(), {"vmem": set(), "lds": set()}
        pending_writes, stores, reads = [], set(), set()
        published, mma = False, "mfma" not in ops
        for item in loop["body"]:
            op, at = item["op"], f"q={q}, op={item['id']}"
            addresses = lanes[item["id"]]
            if op == "load":
                fragments = []
                for t, a in enumerate(addresses):
                    row = a["row"] + (16*column if item["id"] in expanded else 0)
                    fragments.append([(item["buffer"], row, 32*q+a["k"]+e) for e in range(8)]
                                     if t//64 in item["waves"] else None)
                regs[item["result"]] = fragments
                pending["vmem"].add(item["result"])
            elif op == "wait":
                if item["counter"] == "lds":
                    for slot, address, value in pending_writes:
                        memory[slot][address] = value
                    pending_writes.clear()
                ready.update(pending[item["counter"]])
                pending[item["counter"]].clear()
            elif op == "global_store":
                dest = item["buffer"]
                require(dest in written and plan["grid"][0] == 1, "producer_collision", at)
                require(item["value"] in ready, "completion_not_established", at)
                for t, a in enumerate(addresses):
                    if t//64 in item["waves"]:
                        for by in range(plan["grid"][1]):
                            for e, (src, r, k) in enumerate(regs[item["value"]][t]):
                                index = (rows*by+a["row"])*buffers[dest]["shape"][1]+32*q+a["k"]+e
                                require(index not in written[dest], "producer_collision", at)
                                written[dest][index] = (src, ((0 if src in column_buffers else rows*by)+r)*buffers[src]["shape"][1]+k)
            elif op == "store":
                slot = item["slot"]
                require(retired and not published, "premature_reuse", at)
                require(item["value"] in ready, "completion_not_established", at)
                for t, a in enumerate(addresses):
                    if t//64 not in item["waves"]:
                        continue
                    for e, value in enumerate(regs[item["value"]][t]):
                        address = a["offset"]//2 + e + (512*column if item["id"] in expanded else 0)
                        require((slot, address) not in stores, "producer_collision", f"{at}, {slot}:{address}")
                        stores.add((slot, address))
                        pending_writes.append((slot, address, (q, value)))
            elif op == "barrier_publish":
                require(not pending_writes and needed <= stores
                        and all(memory[s].get(a, (None,))[0] == q for s, a in needed), "publication_not_established", at)
                published, retired = True, False
            elif op == "read":
                slot, fragments = item["slot"], []
                require(published and not retired, "publication_not_established", at)
                for t, a in enumerate(addresses):
                    require(evaluate(generation, {"q": q, "t": t, "w": t//64, "l": t%64, "j": 0}) == q, "stale_generation", at)
                    fragment = []
                    for e in range(8):
                        address = a["offset"]//2 + e + (512*column if item["id"] in expanded else 0)
                        value = memory[slot].get(address)
                        require(value is not None and value[0] == q, "stale_generation", f"{at}, {slot}:{address}")
                        fragment.append(value[1])
                    fragments.append(fragment)
                regs[item["result"]] = fragments
                pending["lds"].add(item["result"])
                reads.add(item["result"])
            elif op == "mfma":
                require({item["a"], item["b"]} <= ready, "completion_not_established", at)
                for t in range(threads):
                    env = {"t": t, "w": t//64, "l": t%64}
                    for operand, buffer in (("a", "A"), ("b", "W")):
                        row = evaluate(expression(TARGET[operand+"_row"]), env) + (16*column if buffer == "W" else 0)
                        k = evaluate(expression(TARGET["k"]), env)
                        wanted = [(buffer, row, 32*q+k+e) for e in range(8)]
                        require(regs[item[operand]][t] == wanted, "fragment_map_mismatch", f"{at}, {operand}, t={t}")
                mma = True
            elif op == "barrier_retire":
                require(published and reads == {r["result"] for r in readers} and not pending["lds"], "retirement_not_established", at)
                retired = True
        require(mma and retired and not pending_writes and not any(pending.values()), "loop_end_obligation", f"q={q}")
    effects = []
    for dest, writes in written.items():
        require(len(writes) == buffers[dest]["shape"][0]*buffers[dest]["shape"][1], "output_coverage", dest)
        sources = {value[0] for value in writes.values()}
        mismatch = next(([i, src, index] for i, (src, index) in writes.items() if i != index), None)
        effects.append({"destination": dest, "source": next(iter(sources)) if len(sources) == 1 else None,
                        "elements": len(writes), "same_index": mismatch is None, "first_mismatch": mismatch})
    return {
        "status": "checked", "contract": plan["contract"], "shape": list(kernel_shape), "threads_enumerated": threads,
        "iterations_enumerated": K//32, "partitions": parts, "column_tiles": columns, "output_owners_per_block": 4*threads*columns if "mfma" in ops else None,
        "lds_bytes": max((d["base"] + d["bytes"] for d in lds.values()), default=0),
        "buffers": buffers, "column_operations": sorted(expanded), "global_stores": effects,
        "scope": "fixed-plan addresses, provenance, conservative publication/retirement protocol",
        "formal_proof": "not_implemented", "isa_translation_validation": "not_implemented",
        "hardware_numeric_semantics": "unknown",
    }


def emit(plan, kernel_shape, buffers=None, *, tile_views=None):
    checked = check(plan, kernel_shape, buffers, tile_views=tile_views)
    buffers, expanded = checked["buffers"], set(checked["column_operations"])
    threads = plan["block"][0]
    wave_count, rows = threads//64, threads//4
    target = {name: render(expression(text)) for name, text in TARGET.items()}
    columns = range(plan.get("column_tiles", 1))
    operands = ", ".join(f"bv{i}{{}}, bf{i}{{}}" for i in columns)
    accumulators = ", ".join(f"acc{i}{{0.f,0.f,0.f,0.f}}" for i in columns)
    totals = ", ".join(f"total{i}{{0.f,0.f,0.f,0.f}}" for i in columns)
    reduce_parts = "\n    ".join(f"total{i} += acc{i};" for i in columns) if "mfma" in plan else ""
    parts = plan["loop"].get("partitions", 1)
    chunk = plan["loop"]["iterations"]//parts
    names, body, serial = {}, [], Counter()
    for item in (x for x in plan["loop"]["body"] if "result" in x):
        prefix = ("b" if item["id"] in expanded else "a") + ("v" if item["op"] == "load" else "f")
        names[item["result"]] = [prefix + (str(i) if item["id"] in expanded else (f"_{serial[prefix]}" if serial[prefix] else "")) for i in (columns if item["id"] in expanded else range(1))]
        serial[prefix] += 1
    for item in plan["loop"]["body"]:
        op, code = item["op"], []
        address = {field: render(expression(item[field])) for field in ("row", "k", "offset") if field in item}
        if "waves" in item:
            guard = "" if item["waves"] == list(range(wave_count)) else "if (" + " || ".join(f"w == {w}" for w in item["waves"]) + ") "
        if op in ("load", "store", "read", "global_store"):
            space = item.get("buffer", item.get("slot"))
            fragments = columns if item["id"] in expanded else range(1)
            for i in fragments:
                if "buffer" in item:
                    origin = f"n0 + {16*i}u" if item["id"] in expanded else "m0"
                    if tile_views is not None and item["id"] in expanded:
                        origin = "w0 + " + origin
                    pointer = f"{space} + ({origin} + {address['row']})*{buffers[space]['shape'][1]}u + 32u*q + {address['k']}"
                    if op == "load":
                        value = names[item["result"]][i]
                        init = f"{value} = u4{{0,0,0,0}}; " if guard else ""
                        code.append(f"{init}{guard}{value} = *reinterpret_cast<const u4*>({pointer});")
                    else:
                        code.append(f"{guard}*reinterpret_cast<u4*>({pointer}) = {names[item['value']][i]};")
                else:
                    base = plan["lds"][space]["base"] + (1024*i if item["id"] in expanded else 0)
                    offset = f"lds_base + {base}u + {address['offset']}"
                    if op == "store":
                        code.append(f'{guard}asm volatile("ds_write_b128 %0, %1" :: "v"({offset}), "v"({names[item["value"]][i]}) : "memory");')
                    else:
                        code.append(f'asm volatile("ds_read_b128 %0, %1" : "=&v"({names[item["result"]][i]}) : "v"({offset}) : "memory");')
        elif op == "wait":
            counter, defining = ("vmcnt", "load") if item["counter"] == "vmem" else ("lgkmcnt", "read")
            live = ", ".join(f'"+v"({name})' for x in plan["loop"]["body"] if x["op"] == defining for name in names[x["result"]])
            code.append(f'asm volatile("s_waitcnt {counter}(0)" : {live} :: "memory");')
        elif op == "mfma":
            code = [f"{item['c']}{i} = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(b8, {names[item['a']][0]}), __builtin_bit_cast(b8, {names[item['b']][i]}), {item['c']}{i}, 0, 0, 0);" for i in columns]
        else:
            code.append("__syncthreads();")
        body.append(f"    // HEIR {item['id']}\n    " + "\n    ".join(code))
    body = "\n".join(body)
    stores = ""
    if "mfma" in plan:
        N = buffers["C"]["shape"][1]
        stores = "\n".join(f'''  u4 acc_bits{i}=__builtin_bit_cast(u4, total{i});
  #pragma unroll
  for (unsigned j=0; j<4u; ++j) {{
    uint32_t bits=acc_bits{i}[j];
    uint16_t result=uint16_t((bits+0x7fffu+((bits>>16u)&1u))>>16u);
    C[(m0+{target['c_row']})*{N}u+n0+{16*i}u+{target['c_col']}] = result;
  }}''' for i in columns)
    lds = f"  __shared__ __align__(16) uint32_t smem[{checked['lds_bytes']//4}];\n" if "lds" in plan else ""
    lds_base = "  const unsigned lds_base=static_cast<unsigned>(reinterpret_cast<uintptr_t>(smem));\n" if "lds" in plan else ""
    declarations = f"u4 av{{}}, af{{}}, {operands};\n  f4 {totals};" if "mfma" in plan else "u4 " + ", ".join(name+"{}" for group in names.values() for name in group) + ";"
    initialize = f"    f4 {accumulators};\n" if "mfma" in plan else ""
    reduction = f"    // HEIR ordered FP32 partial reduction\n    {reduce_parts}\n" if "mfma" in plan else ""
    abi = ", ".join(("const " if desc["access"] == "read" else "") + "uint16_t* " + name for name, desc in buffers.items())
    origins = f"m0=blockIdx.y*{rows}u, n0=blockIdx.x*{16*len(columns)}u"
    if tile_views is not None:
        abi += ", const uint32_t* views"
        origins = f"m0=views[2u*blockIdx.y], w0=views[2u*blockIdx.y+1u], n0=blockIdx.x*{16*len(columns)}u"
    source = f'''#include <hip/hip_runtime.h>
#include <stdint.h>
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx950__)
#error HEIR requires gfx950
#endif
using u4 = uint32_t __attribute__((ext_vector_type(4), may_alias));
using b8 = __bf16 __attribute__((ext_vector_type(8)));
using f4 = float __attribute__((ext_vector_type(4)));
extern "C" __global__ __launch_bounds__({threads})
void heir_gemm({abi}) {{
{lds}  const unsigned t=threadIdx.x, w=t/64u, l=t%64u;
  const unsigned {origins};
{lds_base}  {declarations}
  #pragma unroll 1
  for (unsigned part=0; part<{parts}u; ++part) {{
{initialize}    #pragma unroll 1
    for (unsigned q=part*{chunk}u; q<(part+1u)*{chunk}u; ++q) {{
{body}
    }}
{reduction}  }}
{stores}
}}
'''
    if "mfma" not in plan:
        return source
    return source + f'''// Independent single-instruction litmus; output is FP32 to isolate packing.
extern "C" __global__ __launch_bounds__(64)
void heir_mfma(const uint16_t* A, const uint16_t* W, float* C) {{
  const unsigned l=threadIdx.x, w=0u;
  u4 a=*reinterpret_cast<const u4*>(A+{target['a_row']}*32u+{target['k']});
  u4 b=*reinterpret_cast<const u4*>(W+{target['b_row']}*32u+{target['k']});
  f4 c=__builtin_amdgcn_mfma_f32_16x16x32_bf16(
    __builtin_bit_cast(b8,a), __builtin_bit_cast(b8,b), f4{{0.f,0.f,0.f,0.f}}, 0,0,0);
  for (unsigned j=0; j<4u; ++j) C[{target['c_row']}*16u+{target['c_col']}]=c[j];
}}
'''
