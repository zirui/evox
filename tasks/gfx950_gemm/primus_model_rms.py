"""Experimental TP1 Llama final RMSNorm pairing; no production registration."""
import ctypes
from functools import wraps
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
from time import perf_counter

from judge import digest, save
from primus_row_judge import build_kernel, dispatch, hip_device
from row_ir import bind_row, emit_row


def main():
    import torch
    import transformer_engine.pytorch as te
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.constants import TE_DType

    out = Path(os.environ["HEIR_MODEL_OUTPUT"])
    out.mkdir()
    arm = os.environ["HEIR_MODEL_ARM"]
    if arm not in {"preflight", "reference", "candidate"} or (os.environ["RANK"],os.environ["WORLD_SIZE"]) != ("0","1"):
        raise RuntimeError("requires a known arm and TP1")
    hip = hip_device(torch,os.environ["HEIR_MODEL_PCI"])
    ptr = ctypes.c_void_p
    plan = {"operations":["vec8","square_sum","rms_scale","save_inv_rms"],"waves":2,"width":2048}
    source = emit_row(plan)
    bindings = {rows:bind_row(plan,(rows,)) for rows in (512,73,17)}
    module, fn = ptr(), ptr()
    artifact = None
    if arm == "preflight":
        save(out/"plan.json",plan)
        module,fn,artifact = build_kernel(hip,out,source,"heir_rms")
    elif arm == "candidate":
        prior = Path(os.environ["HEIR_MODEL_PREFLIGHT"])
        result = json.loads((prior/"result.json").read_text())
        artifact = result["artifact"]
        elf = prior/"kernel.hsaco"
        if (not result["checked"] or len(result["cases"]) != 3
                or artifact["source_sha256"] != sha256(source.encode()).hexdigest()
                or digest(elf) != artifact["hsaco_sha256"]):
            raise RuntimeError("candidate artifact does not match the checked preflight")
        if hip.hipModuleLoad(ctypes.byref(module),bytes(elf)) or hip.hipModuleGetFunction(ctypes.byref(fn),module,b"heir_rms"):
            raise RuntimeError("cannot load checked ELF")

    def forward(x,w,eps):
        rows = x.numel()//2048
        binding = bindings[rows]
        y, inv = torch.empty_like(x), torch.empty(rows,device=x.device,dtype=torch.float32)
        dispatch(torch,hip,fn,binding["grid"],binding["block"],ptr(x.data_ptr()),ptr(w.data_ptr()),ptr(y.data_ptr()),
                 ctypes.c_float(eps),ptr(inv.data_ptr()))
        return y,inv

    if arm == "preflight":
        rng = torch.Generator(device="cuda").manual_seed(496)
        cases = []
        for rows, zero in ((512,False),(73,False),(17,True)):
            x = torch.randn(rows,2048,dtype=torch.bfloat16,device="cuda",generator=rng)*.5
            if zero:
                x.zero_()
            w = torch.randn(2048,dtype=torch.bfloat16,device="cuda",generator=rng)*.25 + 1
            dy = torch.randn(x.shape,dtype=torch.bfloat16,device="cuda",generator=rng)*.125
            eps=1e-6
            y,inv=forward(x,w,eps)
            ref,_,ref_inv=tex.rmsnorm_fwd(x,w,eps,None,None,TE_DType[x.dtype],0,False)
            dx,dw=tex.rmsnorm_bwd(dy,x,inv,w,0,False)
            ref_dx,ref_dw=tex.rmsnorm_bwd(dy,x,ref_inv,w,0,False)
            for a,b,atol,rtol in ((y,ref,.01,.01),(inv,ref_inv,1e-5,1e-5),
                                  (dx,ref_dx,.001,.01),(dw,ref_dw,.002,.01)):
                torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
            # Both native and candidate gradients must agree with an independent FP64 formula.
            fx,fw,fd=x.double().cpu(),w.double().cpu(),dy.double().cpu()
            inv64=(fx.square().mean(-1,keepdim=True)+eps).rsqrt()
            dx64=(fd*fw-fx*(fd*fw*fx).mean(-1,keepdim=True)*inv64.square())*inv64
            dw64=(fd*fx*inv64).sum(0)
            torch.testing.assert_close(dx.cpu(),dx64.bfloat16(),atol=.001,rtol=.01)
            torch.testing.assert_close(dw.cpu(),dw64.bfloat16(),atol=.002,rtol=.01)
            cases.append({"rows":rows,"zero":zero,"inv_max_abs":(inv-ref_inv).abs().max().item(),
                          "dx_max_abs":(dx.float()-ref_dx.float()).abs().max().item(),
                          "dw_max_abs":(dw.float()-ref_dw.float()).abs().max().item()})
        if hip.hipModuleUnload(module):
            raise RuntimeError("HIP unload failed")
        save(out/"result.json",{"checked":True,"cases":cases,"artifact":artifact})
        return

    import yaml
    from megatron.core import datasets
    datasets.__path__.append(os.environ["HEIR_DATASET_HELPER_DIR"])
    from megatron.core.datasets import helpers_cpp
    from megatron.training import get_args, training

    frozen = Path(os.environ["HEIR_MODEL_CONFIG"])
    overrides = yaml.safe_load(frozen.read_text())["modules"]["pre_trainer"]["overrides"]
    length, nsteps = overrides["seq_length"], overrides["train_iters"]
    if length not in (256,512) or type(nsteps) is not int or not 2<=nsteps<=64:
        raise RuntimeError("outside the bounded training experiment")
    route = "heir" if length==512 else "fallback"
    recipe = {"seq_length":length,"train_iters":nsteps,"seed":overrides.get("seed"),"route":route}
    helper = Path(helpers_cpp.__file__).resolve()
    if helper.parent != Path(os.environ["HEIR_DATASET_HELPER_DIR"]).resolve():
        raise RuntimeError("unexpected dataset helper")

    roctx=ctypes.CDLL("librocprofiler-sdk-roctx.so")
    roctx.roctxRangePushA.argtypes=[ctypes.c_char_p]
    traced = os.getenv("HEIR_MODEL_TRACE") == "1"
    calls={"forward":0,"backward":0,"fallback":0}
    steps, hooked = [], []
    weight_identity = {}

    class FinalRMS(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,w,eps):
            if traced:
                torch.cuda.synchronize()
                if roctx.roctxRangePushA(f"heir-final-rms-forward-{calls['forward']+1}".encode())<0:
                    raise RuntimeError("forward marker rejected")
            try:
                y,inv=forward(x,w,eps)
                if traced:
                    torch.cuda.synchronize()
            finally:
                if traced:
                    roctx.roctxRangePop()
            ctx.save_for_backward(x,w,inv)
            calls["forward"]+=1
            return y

        @staticmethod
        def backward(ctx,dy):
            x,w,inv=ctx.saved_tensors
            if dy.dtype!=x.dtype or dy.device!=x.device or dy.shape!=x.shape:
                raise RuntimeError("unsupported loss gradient ABI")
            dy=dy.contiguous().view(-1,2048)
            if traced:
                torch.cuda.synchronize()
                if roctx.roctxRangePushA(f"heir-final-rms-backward-{calls['backward']+1}".encode())<0:
                    raise RuntimeError("backward marker rejected")
            try:
                dx,dw=tex.rmsnorm_bwd(dy,x.view(-1,2048),inv,w,0,False)
                if traced:
                    torch.cuda.synchronize()
            finally:
                if traced:
                    roctx.roctxRangePop()
            calls["backward"]+=1
            return dx.view_as(x),dw,None

    get_model = training.get_model

    @wraps(get_model)
    def bind(*args,**kwargs):
        effective=get_args()
        if (effective.seq_length!=length or effective.train_iters!=nsteps
                or (recipe["seed"] is not None and effective.seed!=recipe["seed"])):
            raise RuntimeError("effective training recipe differs from the frozen input")
        roots=get_model(*args,**kwargs)
        for root in roots:
            for name,layer in root.named_modules():
                if not name.endswith(".decoder.final_layernorm"):
                    continue
                if type(layer) is not te.RMSNorm:
                    raise RuntimeError(f"unexpected final norm {type(layer)}")
                hooked.append(name)
                weight_identity["initial_sha256"] = sha256(layer.weight.detach().view(torch.uint8).cpu().numpy()).hexdigest()
                if arm=="reference":
                    continue
                native=layer.forward

                def candidate(x, *, _layer=layer, _native=native):
                    w=_layer.weight
                    if (x.shape!=(512,1,2048) or w.shape!=(2048,) or w.dtype!=torch.bfloat16
                            or x.dtype!=w.dtype or not x.is_cuda or x.device!=w.device
                            or not x.is_contiguous() or not w.is_contiguous() or x.data_ptr()%16 or w.data_ptr()%16
                            or torch.is_autocast_enabled("cuda") or _layer.zero_centered_gamma
                            or _layer.use_rmsnorm_triton or any(_layer._sm_margins.values())
                            or not math.isfinite(_layer.eps) or _layer.eps<=0):
                        calls["fallback"]+=1
                        if traced:
                            torch.cuda.synchronize()
                            if roctx.roctxRangePushA(f"heir-final-rms-fallback-{calls['fallback']}".encode())<0:
                                raise RuntimeError("fallback marker rejected")
                        try:
                            y=_native(x)
                            if traced:
                                torch.cuda.synchronize()
                            return y
                        finally:
                            if traced:
                                roctx.roctxRangePop()
                    return FinalRMS.apply(x,w,_layer.eps)

                layer.forward=candidate
        if len(hooked)!=1:
            raise RuntimeError(f"expected one final norm, got {hooked}")
        return roots

    step = training.train_step

    @wraps(step)
    def captured(*args,**kwargs):
        torch.cuda.synchronize()
        if roctx.roctxRangePushA(f"llama-pair-step-{len(steps)+1}".encode())<0:
            raise RuntimeError("ROCTx step marker rejected")
        start=perf_counter()
        try:
            result=step(*args,**kwargs)
            torch.cuda.synchronize()
            elapsed=(perf_counter()-start)*1e3
        finally:
            roctx.roctxRangePop()
        loss=float(result[0]["lm loss"])
        grad_norm=float(result[5])
        if result[1] or not all(math.isfinite(x) for x in (loss,grad_norm)):
            raise RuntimeError("nonfinite or skipped training step")
        steps.append({"loss":loss,"grad_norm":grad_norm,"wall_ms":elapsed,"calls":dict(calls)})
        return result

    training.get_model,training.train_step=bind,captured
    runpy.run_module("primus.cli.main",run_name="__main__",alter_sys=True)
    active = arm=="candidate" and route=="heir"
    expected = {"forward":nsteps if active else 0,"backward":nsteps if active else 0,
                "fallback":nsteps if arm=="candidate" and not active else 0}
    if len(steps)!=nsteps or len(hooked)!=1 or calls!=expected:
        raise RuntimeError(f"incomplete final norm pairing: steps={len(steps)}, calls={calls}")
    if arm=="candidate" and hip.hipModuleUnload(module):
        raise RuntimeError("HIP unload failed")
    save(out/"result.json",{"arm":arm,"profiled":traced,"steps":steps,"hooked":hooked,"calls":calls,"artifact":artifact,
                            "binding":bindings[512] if active else None,
                            "weight_identity":weight_identity,"frozen_sha256":digest(frozen),"recipe":recipe,
                            "dataset_helper_sha256":digest(helper),"te_extension_sha256":digest(Path(tex.__file__)),
                            "machine_verified":False,"eligible":False})


if __name__ == "__main__":
    main()
