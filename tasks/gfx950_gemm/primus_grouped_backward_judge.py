"""TP1 Primus grouped BF16 backward correctness probe with HEIR contractions."""
import argparse
import ctypes
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

from heir import emit, read_plan
from judge import digest, save
from primus_row_judge import build_kernel, dispatch, hip_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pci", required=True)
    parser.add_argument("--batched", action="store_true", help="use one checked tile-view launch per gradient")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir()
    import torch
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.training.global_vars import set_args
    from primus.backends.megatron.core.extensions import primus_turbo as primus

    hip, ptr = hip_device(torch, args.pci), ctypes.c_void_p
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
    set_args(argparse.Namespace(offload=False, offload_ops=[]))
    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=1,
                               bf16=True, params_dtype=torch.bfloat16, sequence_parallel=False,
                               gradient_accumulation_fusion=False, use_cpu_initialization=False)
    layer = primus.PrimusTurboGroupedLinear(4, 128, 128, parallel_mode=None, config=config,
                                           init_method=torch.nn.init.zeros_, bias=False, skip_bias_add=False,
                                           is_expert=True, pg_collection=ProcessGroupCollection(expt_tp=None)).train()
    ops = primus.primus_turbo_torch.ops
    native = ops.grouped_gemm
    kernels, tables = {}, {}
    for key, shape in (("dx",(64,128,128)),("dw",(128,128,64))):
        m,n,k = shape
        views, buffers = None, None
        if args.batched:
            views = [(row, row//m*n) for row in range(0,4*m,32)]
            m *= 4
            buffers = {"A":{"shape":[m,k],"access":"read"}, "W":{"shape":[4*n,k],"access":"read"},
                       "C":{"shape":[m,n],"access":"write"}}
            save(out/(key+"-views.json"), views)
        plan = read_plan(Path(__file__).with_name("reference_plan.json"))
        plan.update(contract=key,grid=[n//16,m//32,1])
        plan["loop"].update(iterations=k//32,partitions=1)
        save(out/(key+"-plan.json"), plan)
        module, fn, artifact = build_kernel(hip,out,emit(plan,(m,n,k),buffers,tile_views=views),"heir_gemm",key)
        kernels[key] = (module, fn, plan["grid"], plan["block"], artifact)
        if views is not None:
            tables[key] = torch.tensor(views,dtype=torch.int32,device="cuda")
    reference = layer.weights
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    rng = torch.Generator(device="cuda").manual_seed(763)
    with torch.no_grad():
        reference.copy_(torch.randint(-8,9,reference.shape,device="cuda",generator=rng)/64)
    frozen = reference.detach().clone()
    cases = []

    for label, lengths in (("empty_expert",(31,0,1,33)), ("holdout",(0,17,49,1))):
        offsets = list(accumulate(lengths, initial=0))
        x, upstream = ((torch.randint(-8,9,(offsets[-1],128),device="cuda",generator=rng)/64).bfloat16() for _ in range(2))
        x.requires_grad_()
        x_before = x.detach().clone()
        splits = torch.tensor(lengths,device="cuda",dtype=torch.int64)
        want_x = torch.empty_like(x)
        want_w = torch.zeros_like(reference)
        with torch.no_grad():
            for g,(a,b) in enumerate(zip(offsets,offsets[1:])):
                if a < b:
                    dy = upstream[a:b].float().cpu()
                    want_x[a:b].copy_((dy@frozen[g].float().cpu()).bfloat16())
                    want_w[g].copy_((dy.T@x_before[a:b].float().cpu()).bfloat16())

        class Gradients(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a,w):
                ctx.save_for_backward(a,w)
                return native(a,w,splits,trans_b=True)

            @staticmethod
            def backward(ctx, dy):
                a,w = ctx.saved_tensors
                da,dw = torch.empty_like(a),torch.zeros_like(w)
                if args.batched:
                    dy_rows = dy.new_zeros((4,64,128))
                    dw_a, dw_w = (dy.new_zeros((4,128,64)) for _ in range(2))
                    for expert,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
                        t = hi-lo
                        dy_rows[expert,:t].copy_(dy[lo:hi])
                        dw_a[expert,:,:t].copy_(dy[lo:hi].T)
                        dw_w[expert,:,:t].copy_(a[lo:hi].T)
                    tmp = dy.new_empty((4,64,128))
                    for key,left,right,dst in (("dx",dy_rows,w.transpose(1,2).contiguous(),tmp),("dw",dw_a,dw_w,dw)):
                        _, fn, grid, block, _ = kernels[key]
                        dispatch(torch,hip,fn,grid,block,*(ptr(x.data_ptr()) for x in (left,right,dst,tables[key])))
                    for expert,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
                        da[lo:hi].copy_(tmp[expert,:hi-lo])
                else:
                    for expert,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
                        if lo == hi:
                            continue
                        t = hi-lo
                        dy_rows = dy.new_zeros((64,128)); dy_rows[:t].copy_(dy[lo:hi])
                        dw_a = dy.new_zeros((128,64)); dw_a[:,:t].copy_(dy[lo:hi].T)
                        dw_w = dy.new_zeros((128,64)); dw_w[:,:t].copy_(a[lo:hi].T)
                        tmp = dy.new_empty((64,128))
                        for key,left,right,dst in (("dx",dy_rows,w[expert].T.contiguous(),tmp),("dw",dw_a,dw_w,dw[expert])):
                            _, fn, grid, block, _ = kernels[key]
                            dispatch(torch,hip,fn,grid,block,*(ptr(x.data_ptr()) for x in (left,right,dst)))
                        da[lo:hi].copy_(tmp[:t])
                if getattr(w,"main_grad",None) is not None:
                    w.main_grad.add_(dw.float())
                    return da, None
                return da,dw

        def replacement(a,w,lens,*,trans_b):
            if a is not x or w is not reference or lens is not splits or not trans_b:
                raise RuntimeError("unexpected grouped backward ABI")
            return Gradients.apply(a,w)

        snapshots, marks = {}, {}
        for arm, fn in (("reference",native),("candidate",replacement)):
            with patch.object(ops,"grouped_gemm",fn):
                y,bias = layer(x,splits)
                if bias is not None:
                    raise RuntimeError("unexpected grouped bias")
                marker = f"backward-{label}-{arm}"
                torch.cuda.synchronize()
                if roctx.roctxRangePushA(marker.encode()) < 0:
                    raise RuntimeError("cannot start backward marker")
                dx,dw = torch.autograd.grad(y,(x,reference),upstream)
                torch.cuda.synchronize()
                roctx.roctxRangePop()
                torch.testing.assert_close(dx,want_x,atol=0,rtol=0)
                torch.testing.assert_close(dw,want_w,atol=0,rtol=0)
                snapshots[arm],marks[arm] = (y.detach(),dx,dw),marker
        torch.testing.assert_close(snapshots["reference"][0],snapshots["candidate"][0],atol=0,rtol=0)
        initial = torch.full_like(reference,0.25,dtype=torch.float32)
        reference.main_grad = initial.clone()
        try:
            with patch.object(ops,"grouped_gemm",replacement):
                for _ in range(2):
                    y,_ = layer(x,splits)
                    dx, dw = torch.autograd.grad(y,(x, reference),upstream,allow_unused=True)
                    if dw is not None:
                        raise RuntimeError("accumulation also returned a weight gradient")
                    torch.testing.assert_close(dx,want_x,atol=0,rtol=0)
            torch.testing.assert_close(reference.main_grad,initial+2*want_w.float(),atol=0,rtol=0)
        finally:
            del reference.main_grad
        if ops.grouped_gemm is not native or not torch.equal(x_before,x) or not torch.equal(frozen,reference):
            raise RuntimeError("forward/backward changed the input or weights")
        cases.append({"kind":"grouped_backward","case":label,"offsets":offsets,"markers":marks,
                      "heir_dispatches":2 if args.batched else 2*sum(bool(t) for t in lengths),
                      "accumulation":"two BF16 wgrad results added to initialized FP32 main_grad",
                      "reference_matches_oracle":True})
    for module,*_ in kernels.values():
        if hip.hipModuleUnload(module):
            raise RuntimeError("HIP unload failed")
    save(out/"result.json", {"cases":cases,"artifacts":{k:v[-1] for k,v in kernels.items()},"pci":args.pci,
                            "primus_sha256":digest(Path(primus.__file__)),"numerically_checked":True,
                            "machine_verified":False,"eligible":False})


if __name__ == "__main__":
    main()
