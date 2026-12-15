"""One-device correctness probe for trusted tile views, not a ranking judge."""
import argparse
import ctypes
import os
from pathlib import Path
import shutil

from heir import emit, read_plan, require
from judge import command, digest, missing_isa_features, save, validate_inputs

# Same public BF16 NT dimensions and frozen B lengths as the YAKK DeepSeek-V3 fixture.
DEEPSEEK_V3_LENGTHS = (127, 0, 1, 129, 255, 257, 63, 65, 31, 33, 64, 128, 256, 111, 221, 307)


def group_views(lengths, rows, n):
    """Pack each logical run separately. Empty runs retain a weight slab."""
    require(rows > 0 and n > 0 and lengths and all(type(x) is int and x >= 0 for x in lengths)
            and any(lengths), "group_views", "expected nonnegative nonempty runs and positive geometry")
    views, starts = [], []
    for owner, length in enumerate(lengths):
        start = rows*len(views)
        starts.append(start)
        views.extend((row, owner*n) for row in range(start, start+length, rows))
    return views, starts


def check_group_owners(views, starts, lengths, rows, n):
    weights = dict(views)
    for owner, (start, length) in enumerate(zip(starts, lengths, strict=True)):
        for row in range(start, start+length, rows):
            require(weights.get(row) == owner*n, "group_owner", f"packed row {row}: expected owner {owner}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new evidence directory")
    cli.add_argument("--pci", required=True, help="PCI identity of the only exposed MI355X")
    cli.add_argument("--columns", type=int, choices=(1, 4), default=1, help="baseline or four-column A reuse")
    cli.add_argument("--waves", type=int, choices=(2, 4), default=2, help="waves sharing the W tile")
    args = cli.parse_args()
    out = args.output.resolve()
    out.mkdir()
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible ROCm GPU")
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx950" or "MI355X" not in props.name:
        raise RuntimeError(f"unexpected GPU {props.name} / {props.gcnArchName}")
    hip, ptr = ctypes.CDLL("libamdhip64.so.7"), ctypes.c_void_p
    hip.hipModuleLoad.argtypes = [ctypes.POINTER(ptr), ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ptr), ptr, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [ptr] + [ctypes.c_uint]*7 + [ptr, ctypes.POINTER(ptr), ptr]
    hip.hipModuleUnload.argtypes = [ptr]
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]

    def checked(status):
        if status:
            raise RuntimeError(f"HIP error {status}")

    pci = ctypes.create_string_buffer(32)
    checked(hip.hipDeviceGetPCIBusId(pci, len(pci), 0))
    if pci.value.decode() != args.pci:
        raise RuntimeError(f"unexpected PCI device {pci.value!r}")
    save(out/"environment.json", {"device": props.name, "arch": props.gcnArchName, "pci": args.pci,
                                  "torch": torch.__version__, "hip": torch.version.hip,
                                  "source_sha256": {name: digest(Path(__file__).with_name(name))
                                                    for name in ("heir.py", "judge.py", "tile_view_judge.py", "reference_plan.json")}})
    command(["hipcc", "--version"], out/"compiler.log")
    plan = read_plan(Path(__file__).with_name("reference_plan.json"))
    plan["column_tiles"] = args.columns
    plan["lds"]["B"]["bytes"] = 1024*args.columns
    plan["block"][0] = 64*args.waves
    plan["lds"]["A"]["bytes"] = plan["lds"]["B"]["base"] = 1024*args.waves
    for item in plan["loop"]["body"]:
        if item["id"] in {"ga", "sa"}:
            item["waves"] = list(range(args.waves))
    rows = plan["block"][0]//4
    results = []
    # Dense runs exactly the same inputs and plan twice, with and without an explicit view.
    for name, lengths, n, k in (("dense_fixed", (128,), 512, 512), ("dense_table", (128,), 512, 512),
                                 ("deepseek_v3_grouped", DEEPSEEK_V3_LENGTHS, 7168, 2048)):
        case = out/name
        case.mkdir()
        views, starts = group_views(lengths, rows, n)
        m = rows*len(views)
        views.reverse()  # Exercise table-based A/C origins, not blockIdx.y * rows.
        check_group_owners(views, starts, lengths, rows, n)
        if len(lengths) > 1:
            active = sorted({weight for _, weight in views})
            compressed = [(row, active.index(weight)*n) for row, weight in views]
            try:
                check_group_owners(compressed, starts, lengths, rows, n)
            except ValueError as exc:
                save(case/"rejected-owner.json", {"error": str(exc), "dispatched": False})
            else:
                raise AssertionError("compressed expert table passed")
        table = None if name == "dense_fixed" else views
        plan.update(contract=name, grid=[n//(16*args.columns), m//rows, 1])
        plan["loop"]["iterations"] = k//32
        buffers = {key: {"shape": list(shape), "access": access} for key, shape, access in
                   (("A", (m,k), "read"), ("W", (len(lengths)*n,k), "read"), ("C", (m,n), "write"))}
        source, bundle, binary = (case/f for f in ("kernel.hip.cpp", "kernel.bundle.hsaco", "kernel.hsaco"))
        source.write_text(emit(plan, (m,n,k), buffers, tile_views=table))
        save(case/"binding.json", {"plan": plan, "buffers": buffers, "views": table,
                                   "logical_runs": lengths, "packed_starts": starts})
        command(["hipcc", "-O3", "-fno-fast-math", "-ffp-contract=off", "--offload-arch=gfx950",
                 "--genco", str(source), "-o", str(bundle)], case/"compile.log")
        if bundle.read_bytes().startswith(b"\x7fELF"):
            shutil.copyfile(bundle, binary)
        else:
            command(["clang-offload-bundler", "--type=o", f"--input={bundle}", "--unbundle",
                     "--targets=hipv4-amdgcn-amd-amdhsa--gfx950", f"--output={binary}"], case/"unbundle.log")
        command(["llvm-objdump", "-d", "--mcpu=gfx950", str(binary)], case/"isa.txt")
        isa = (case/"isa.txt").read_text().split("<heir_gemm>:", 1)[1].split("<heir_mfma>:", 1)[0]
        if missing_isa_features(plan, isa):
            raise RuntimeError("missing expected ISA smoke features")
        module, fn = ptr(), ptr()
        checked(hip.hipModuleLoad(ctypes.byref(module), os.fsencode(binary)))
        try:
            checked(hip.hipModuleGetFunction(ctypes.byref(fn), module, b"heir_gemm"))
            data = None if table is None else torch.tensor(table, dtype=torch.int32, device="cuda")
            a = torch.zeros((m,k), dtype=torch.bfloat16, device="cuda")
            w = torch.zeros((len(lengths)*n,k), dtype=torch.bfloat16, device="cuda")
            guarded = torch.full((m*n+16,), -8, dtype=torch.bfloat16, device="cuda")
            c = guarded[8:-8].view(m,n)
            # Exact two-term dyadic oracle on CPU, independent of the uploaded tile table.
            for seed in (41, 97):
                values = torch.randint(-16, 17, (len(lengths),n,4), generator=torch.Generator().manual_seed(seed))
                values[:,0,:] = torch.arange(1,len(lengths)+1)[:,None]
                indices = [0,31,32,k-1]
                w[:,indices] = (values.reshape(-1,4)/32).to(device="cuda", dtype=torch.bfloat16)
                want = torch.zeros((m,n), dtype=torch.bfloat16)
                for owner, (start, length) in enumerate(zip(starts, lengths, strict=True)):
                    if length:
                        pos = torch.arange(length)+start
                        first = torch.arange(length)%2
                        second = (torch.arange(length)//2)%2+2
                        ix = torch.tensor(indices)
                        a[pos,ix[first]] = 1
                        a[pos,ix[second]] = 0.5
                        want[start:start+length] = ((2*values[owner,:,first].T+values[owner,:,second].T)/64).to(torch.bfloat16)
                c.fill_(float("nan"))
                validate_inputs(torch, (a,w,c), ((m,k),(len(lengths)*n,k),(m,n)))
                tensors = (a,w,c) if data is None else (a,w,c,data)
                pointers = (ptr*len(tensors))(*(t.data_ptr() for t in tensors))
                packed = (ptr*len(tensors))(*(ctypes.addressof(pointers)+i*ctypes.sizeof(ptr) for i in range(len(tensors))))
                checked(hip.hipModuleLaunchKernel(fn,*plan["grid"],*plan["block"],0,
                        ptr(torch.cuda.current_stream().cuda_stream),packed,None))
                torch.testing.assert_close(c.cpu(), want, atol=0, rtol=0)
                if not bool(((guarded[:8] == -8) & (guarded[-8:] == -8)).all()):
                    raise AssertionError("output guard modified")
                if data is not None and data.cpu().tolist() != [list(view) for view in table]:
                    raise AssertionError("view table modified")
            results.append({"case": name, "mismatches": 0, "repetitions": 2, "logical_rows": sum(lengths),
                            "packed_shape": [m,n,k], "code_object_sha256": digest(binary),
                            "binding_sha256": digest(case/"binding.json"), "isa_sha256": digest(case/"isa.txt")})
            save(out/"result.json", {"cases": results, "complete": len(results) == 3, "machine_verified": False})
        finally:
            checked(hip.hipModuleUnload(module))


if __name__ == "__main__":
    main()
