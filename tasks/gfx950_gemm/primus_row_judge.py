"""Single-GPU paired Primus probes for HEIR row reductions; no campaign ranking."""
import argparse
import ctypes
import importlib
from importlib.metadata import version
from pathlib import Path
import shutil
from statistics import median
from time import perf_counter
from unittest.mock import patch

from judge import command, digest, save
from row_ir import bind_row, emit_row


def build_kernel(hip, path, source, symbol, stem="kernel"):
    code, bundle, elf = (path/(stem+suffix) for suffix in (".hip.cpp", ".bundle", ".hsaco"))
    code.write_text(source)
    command(["hipcc", "-O3", "-fno-fast-math", "-ffp-contract=off", "--offload-arch=gfx950", "--genco",
             str(code), "-o", str(bundle)], path/(stem+"-compile.log"))
    with bundle.open("rb") as f:
        linked = f.read(4) == b"\x7fELF"
    if linked:
        shutil.copyfile(bundle, elf)
    else:
        command(["clang-offload-bundler", "--type=o", "--unbundle", f"--input={bundle}",
                 "--targets=hipv4-amdgcn-amd-amdhsa--gfx950", f"--output={elf}"], path/(stem+"-unbundle.log"))
    command(["llvm-objdump", "-d", "--mcpu=gfx950", str(elf)], path/(stem+"-isa.txt"))
    module, fn = ctypes.c_void_p(), ctypes.c_void_p()
    if hip.hipModuleLoad(ctypes.byref(module), bytes(elf)) or hip.hipModuleGetFunction(ctypes.byref(fn), module, symbol.encode()):
        raise RuntimeError(f"failed to load {symbol}")
    return module, fn, {"hsaco_sha256": digest(elf), "source_sha256": digest(code), "isa_sha256": digest(path/(stem+"-isa.txt"))}


def hip_device(torch, pci):
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950:"):
        raise RuntimeError("expected one gfx950 GPU")
    hip, ptr = ctypes.CDLL("libamdhip64.so.7"), ctypes.c_void_p
    hip.hipModuleLoad.argtypes = [ctypes.POINTER(ptr), ctypes.c_char_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ptr), ptr, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [ptr] + [ctypes.c_uint]*7 + [ptr, ctypes.POINTER(ptr), ptr]
    hip.hipModuleUnload.argtypes = [ptr]
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    bus = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(bus, len(bus), 0) or bus.value.decode() != pci:
        raise RuntimeError(f"unexpected PCI identity {bus.value!r}")
    return hip


def dispatch(torch, hip, fn, grid, block, *args):
    ptr = ctypes.c_void_p
    argv = (ptr*len(args))(*(ctypes.addressof(a) for a in args))
    error = hip.hipModuleLaunchKernel(fn, *grid, *block, 0, ptr(torch.cuda.current_stream().cuda_stream), argv, None)
    if error:
        raise RuntimeError(f"HIP launch error {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pci", required=True)
    parser.add_argument("--heldout", action="store_true", help="exercise frozen shapes and a native fallback")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--tiled", action="store_true", help="try vec8 RMSNorm and KV tile16 on the heldout suite")
    schedule.add_argument("--mfma", action="store_true", help="try single-wave vec8 RMSNorm and MFMA Q16/KV32 on the heldout suite")
    parser.add_argument("--long", action="store_true", help="add a 512-token case to the heldout suite")
    parser.add_argument("--head-width", type=int, choices=(64,128), default=128, help="64 exercises the Llama 3.2 1B head geometry")
    args = parser.parse_args()
    if (args.tiled or args.mfma or args.long) and not args.heldout:
        parser.error("--tiled, --mfma and --long require --heldout")
    if args.head_width == 64 and not args.mfma:
        parser.error("--head-width 64 requires --mfma")
    out = args.output.resolve()
    out.mkdir()
    import torch
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.global_vars import set_args
    from primus.backends.megatron.core.extensions import primus_turbo as primus

    norm_ops = importlib.import_module("primus_turbo.pytorch.ops.normalization")
    hip = hip_device(torch, args.pci)
    ptr = ctypes.c_void_p
    set_args(argparse.Namespace(offload=False, offload_ops=[], deterministic_mode=False, enable_turbo_attention_float8=False))
    hidden = 32*args.head_width
    config = TransformerConfig(num_layers=1, hidden_size=hidden, num_attention_heads=32, num_query_groups=8,
                               kv_channels=args.head_width, normalization="RMSNorm", attention_dropout=0.0,
                               bf16=True, params_dtype=torch.bfloat16)
    norm = primus.PrimusTurboRMSNorm(hidden, eps=1e-5, params_dtype=torch.bfloat16, device="cuda").eval()
    gqa = primus.PrimusTurboAttention(config, 1, AttnMaskType.causal, "self",
                                      pg_collection=ProcessGroupCollection(tp=None, cp=None)).eval()
    save(out/"environment.json", {"pci": args.pci, "torch": torch.__version__, "hip": torch.version.hip,
                                  "turbo": version("primus-turbo"), "primus_sha256": digest(Path(primus.__file__)),
                                  "input_provenance": "synthetic tensors, real Primus TP1 forward ABIs"})
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
    results = []
    for kind, width, operations in (("rms",hidden,["square_sum","rms_scale"]),
                                     ("gqa",args.head_width,["causal_prefix","dot_sum","online_max_sum"])):
        for waves in ((1,) if args.mfma else (2,) if args.heldout else (1,2)):
            path = out/f"{kind}-w{waves}"
            path.mkdir()
            enabled = operations
            if args.tiled or args.mfma:
                if kind == "rms":
                    enabled = ["vec8", *operations]
                elif args.mfma:
                    enabled = ["causal_prefix", "mfma_tile16x32", "online_max_sum", "bf16_probability"]
                else:
                    enabled = [operations[0], "kv_tile16", *operations[1:]]
            plan = {"operations": enabled, "waves": waves, "width": width}
            save(path/"plan.json", plan)
            module, fn, artifact = build_kernel(hip, path, emit_row(plan), f"heir_{kind}")
            shapes = ((73,2,True),) if kind == "rms" else ((97,1,True),(96,1,False))
            if not args.heldout:
                shapes = ((128,1,True),(65,2 if kind == "rms" else 1,True))
            if args.long:
                shapes = (*shapes,(512,1,True))
            for length, batch, causal in shapes:
                binding = bind_row(plan,(length*batch,) if kind=="rms" else (batch,length,32,8))
                grid, block = binding["grid"], binding["block"]
                rng = torch.Generator(device="cuda").manual_seed(603+length+batch)

                def tensor(*shape):
                    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)*0.25

                if kind == "rms":
                    a = tensor(length,batch,width)
                    n = a.float().cpu()
                    oracle = n*torch.rsqrt(n.square().mean(-1,keepdim=True)+norm.eps)*norm.weight.float().detach().cpu()
                    owner, leaf, call = norm_ops, "rmsnorm", lambda: norm(a)

                    def candidate(x, gamma, eps):
                        if (x is not a or gamma is not norm.weight or eps != norm.eps or not x.is_contiguous()
                                or (enabled[0] == "vec8" and any(t.data_ptr()%16 for t in (x,gamma)))):
                            raise RuntimeError("RMSNorm ABI changed")
                        y = torch.empty_like(x)
                        dispatch(torch, hip, fn, grid, block,
                                 ptr(x.data_ptr()),ptr(gamma.data_ptr()),ptr(y.data_ptr()),ctypes.c_float(eps))
                        return y
                else:
                    q,k,v = (tensor(length,batch,h,width) for h in (32,8,8))
                    qt,kt,vt = [x.permute(1,2,0,3).float().cpu() for x in (q,k,v)]
                    kt,vt = (x.repeat_interleave(4,dim=1) for x in (kt,vt))
                    logits = (qt@kt.transpose(-1,-2))*width**-0.5
                    if causal:
                        logits.masked_fill_(torch.ones(length,length,dtype=torch.bool).triu(1),float("-inf"))
                    oracle = (logits.softmax(-1)@vt).permute(2,0,1,3).reshape(length,batch,hidden)
                    mask = AttnMaskType.causal if causal else AttnMaskType.no_mask
                    owner, leaf, call = gqa, "attn", lambda: gqa(q,k,v,None,mask)

                    def candidate(query, key, value, **kw):
                        if args.heldout and kw.get("causal") is False:
                            return original(query,key,value,**kw)
                        if (not kw.get("causal") or kw.get("window_size") != (-1,-1)
                                or kw.get("dropout_p") != 0 or kw.get("softmax_scale") is not None
                                or any(kw.get(x) is not None for x in ("bias","sink","alibi_slopes"))
                                or kw.get("return_lse") or kw.get("return_attn_probs")
                                or query.shape != (batch,length,32,width)
                                or any(x.shape != (batch,length,8,width) for x in (key,value))
                                or any(x.device != q.device or x.dtype != torch.bfloat16 for x in (query,key,value))):
                            raise RuntimeError("GQA ABI changed")
                        query,key,value = (x.contiguous() for x in (query,key,value))
                        y = torch.empty_like(query)
                        if args.mfma and any(x.data_ptr()%16 for x in (query,key,value)):
                            raise RuntimeError("MFMA input vector alignment changed")
                        dispatch(torch, hip, fn, grid, block,
                                 *(ptr(x.data_ptr()) for x in (query,key,value,y)), ctypes.c_uint(length), ctypes.c_uint(8))
                        return y

                original = getattr(owner,leaf)
                markers, times, reference_error = {}, {}, None
                with torch.inference_mode():
                    for arm, op in (("reference",original),("candidate",candidate)):
                        with patch.object(owner,leaf,op):
                            call(); torch.cuda.synchronize()
                            marker = f"{kind}-w{waves}-{length}-{batch}-{arm}"
                            if roctx.roctxRangePushA(marker.encode()) < 0:
                                raise RuntimeError(f"cannot start trace marker {marker}")
                            live = call(); torch.cuda.synchronize()
                            roctx.roctxRangePop()
                            markers[arm] = marker
                            try:
                                torch.testing.assert_close(live.cpu(),oracle.bfloat16(),atol=0.01,rtol=0.01)
                            except AssertionError as exc:
                                if arm != "reference":
                                    raise
                                reference_error = str(exc)
                                (path/f"{length}-{batch}-reference-error.txt").write_text(reference_error)
                            ms = []
                            for _ in range(5):
                                start=perf_counter(); call(); torch.cuda.synchronize(); ms.append((perf_counter()-start)*1e3)
                            times[arm] = ms
                if getattr(owner,leaf) is not original:
                    raise RuntimeError("unrestored dispatch")
                results.append({"kind":kind,"waves":waves,"length":length,"batch":batch, "artifact":artifact,
                                "route":"heir" if causal else "fallback", "markers":markers,"wall_ms":times,
                                "binding":binding if causal else None,
                                "median_ms":{a:median(ms) for a,ms in times.items()},
                                "reference_matches_oracle":reference_error is None})
            if hip.hipModuleUnload(module):
                raise RuntimeError("HIP unload failed")
    save(out/"result.json", {"cases":results,"heldout":args.heldout,"numerically_checked":True,
                            "eligible":False,"machine_verified":False})


if __name__ == "__main__":
    main()
