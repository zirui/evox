import copy

import pytest

from heir import bf16_rows
from primus_model_rms_gate import compare
from primus_probe_coverage import reconcile
from row_ir import bind_paged_commit, bind_paged_mla, bind_row, check_kv_handoff, emit_row


def test_row_schedules_share_workgroup_reduction():
    rms = emit_row({"operations":["square_sum","rms_scale"],"waves":2,"width":4096})
    gqa = emit_row({"operations":["causal_prefix","dot_sum","online_max_sum"],"waves":2,"width":128})
    assert rms.split("__device__ __forceinline__ float sum")[1].split('extern "C"')[0] == gqa.split("__device__ __forceinline__ float sum")[1].split('extern "C"')[0]
    assert "s<=p" in gqa and "denom=denom*keep+add" in gqa
    with pytest.raises(ValueError,match="unsupported operation sequence"):
        emit_row({"operations":["dot_sum","online_max_sum"],"waves":2,"width":128})
    with pytest.raises(ValueError,match="invalid geometry"):
        emit_row({"operations":["square_sum","rms_scale"],"waves":3,"width":4096})


def test_vector_and_mfma_schedules_keep_explicit_bounds_and_precision():
    rms = {"operations":["vec8","square_sum","rms_scale"],"waves":2,"width":2048}
    plain = emit_row(rms)
    saved = emit_row({**rms,"operations":[*rms["operations"],"save_inv_rms"]})
    assert "WIDTH/(8*THREADS)" in plain and "float* inv" not in plain
    assert "float* inv" in saved and "if (t==0) inv[blockIdx.x]=factor" in saved
    assert "@@" not in saved and "@@" not in plain
    with pytest.raises(ValueError, match="unsupported operation sequence"):
        emit_row({**rms,"width":2047})
    ops = ["causal_prefix","mfma_tile16x32","online_max_sum","bf16_probability"]
    for width in (64,128):
        text = emit_row({"operations":ops,"waves":1,"width":width})
        assert "mfma_f32_16x16x32_bf16" in text and "prob[r][s]=bits(p)" in text
        assert "base+row+j<length" in text and "key<=base+row+j" in text
    with pytest.raises(ValueError, match="unsupported operation sequence"):
        emit_row({"operations":ops[:-1],"waves":1,"width":64})


def test_shared_view_checks_physical_bounds_and_derives_launch():
    assert bf16_rows("W",(4,16),1,2,8,op="tile[1].load",vector=8) == [32,80]
    with pytest.raises(ValueError,match=r"op=tile\[1\].load buffer=W"):
        bf16_rows("W",(4,16),3,2,8,op="tile[1].load",vector=8)
    with pytest.raises(ValueError,match="buffer=Q"):
        bf16_rows("Q",(4,17),0,4,16,op="dot_sum.load",vector=8)
    plan={"operations":["causal_prefix","mfma_tile16x32","online_max_sum","bf16_probability"],"waves":1,"width":64}
    binding = bind_row(plan,(1,97,32,8))
    assert binding["grid"]==[7,32,1] and binding["block"]==[64,1,1]
    assert binding["byte_bounds"]["K"]==binding["byte_bounds"]["V"]==[0,99328]
    with pytest.raises(ValueError,match="integer_range: op=dot_sum.load buffer=Q"):
        bind_row(plan,(16,65536,32,8))


def test_paged_mla_reuses_typed_bounds_and_preserves_shared_prefix():
    plan = {"operations":["paged_prefix","dot_sum","online_max_sum"],"waves":2,"width":576}
    binding = bind_paged_mla(plan,(2,16,5,16),[0,2,4],[3,0,3,1],[3,16])
    assert binding["grid"]==[1,16,2] and binding["lengths"]==[19,32]
    assert binding["byte_bounds"]["KV"]==[0,5*16*576*2]
    code = emit_row(plan)
    assert "indices[start+s/page_size]" in code and "out[head*512+i]" in code
    with pytest.raises(ValueError,match="op=paged_prefix.load req=1 slot=3 buffer=KV"):
        bind_paged_mla(plan,(2,16,5,16),[0,2,4],[3,0,3,5],[3,16])
    with pytest.raises(ValueError,match="op=paged_prefix req=1 tail=0"):
        bind_paged_mla(plan,(2,16,5,16),[0,2,4],[3,0,3,1],[3,0])
    with pytest.raises(ValueError,match="requires CSR binding"):
        bind_row(plan,(2,))


def test_commit_masks_unaccepted_rows_but_protects_shared_live_prefix():
    plan = {"operations":["prefix_commit"],"waves":2,"width":576}
    shape, offsets, last = (2,16,5,16), [0,2,3], [1,16]
    binding = bind_paged_commit(plan,shape,offsets,[3,2,3],last,[16,16],[1,0],[[32,-1],[48,48]])
    assert binding["write_slots"]==[32,0,0,0] and binding["decode"]["lengths"]==[17,16]
    assert "if (!dst) return;" in emit_row(plan)
    with pytest.raises(ValueError,match="overlaps live prefix"):
        bind_paged_commit(plan,shape,offsets,[3,3,3],last,[16,16],[1,0],[[48,-1],[48,48]])


def test_handoff_requires_current_epoch_even_when_event_slot_matches():
    steps = [["write","producer",0,3,None],["record","producer",0,3,0],
             ["wait","consumer",0,3,0],["read","consumer",0,3,None]]
    assert check_kv_handoff(steps)=={"producer":"producer","consumer":"consumer","layer":0,"epoch":3,"slot":0}
    stale = copy.deepcopy(steps)
    stale[0][3]=stale[1][3]=0
    with pytest.raises(ValueError,match="op=wait event token differs from record"):
        check_kv_handoff(stale)
    with pytest.raises(ValueError,match="expected write -> record -> wait -> read"):
        check_kv_handoff([*steps[:2],steps[3],steps[2]])


def test_attestation_counts_fallback_separately_and_fails_closed():
    result = {"numerically_checked":True,"eligible":False,"cases":[
        {"kind":"gqa","route":"heir","reference_matches_oracle":True,
         "markers":{"reference":"r1","candidate":"c1"}},
        {"kind":"gqa","route":"fallback","reference_matches_oracle":True,
         "markers":{"reference":"r2","candidate":"c2"}}]}
    markers, kernels = [], []
    for i,(marker,kernel) in enumerate(zip(("r1","c1","r2","c2"),
                                           ("gluon_attn_fwd","heir_gqa","gluon_attn_fwd","gluon_attn_fwd")),1):
        start = 10*i
        markers.append({"Function":marker,"Process_Id":"7","Domain":"MARKER_CORE_RANGE_API",
                        "Start_Timestamp":start,"End_Timestamp":start+8})
        kernels.append({"Kernel_Name":kernel,"Dispatch_Id":i,"Agent_Id":"Agent 2",
                        "Start_Timestamp":start+1,"End_Timestamp":start+6})
    report = reconcile(result,markers,kernels,"7")
    assert report["calls"] == {"heir":1,"fallback":1} and report["model_coverage"] is None
    assert report["reference_device_ns"] == {"total":10,"heir_cases":5,"fallback_cases":5}
    with pytest.raises(ValueError,match="missing or duplicate marker"):
        reconcile(result,markers[:-1],kernels,"7")
    overlapping = copy.deepcopy(markers)
    overlapping[1]["Start_Timestamp"] = 16
    with pytest.raises(ValueError,match="overlapping marker"):
        reconcile(result,overlapping,kernels,"7")
    kernels[-1]["Kernel_Name"] = "heir_gqa"
    with pytest.raises(ValueError,match="fallback did not dispatch"):
        reconcile(result,markers,kernels,"7")


def test_model_gate_keeps_timing_separate_from_trace_and_rejects_wrong_backward():
    reference = {"hooked":["module.module.decoder.final_layernorm"], "weight_identity":{},
                 "frozen_sha256":"conf","dataset_helper_sha256":"helper","te_extension_sha256":"te"}
    ref_steps, cand_steps, markers, kernels = [], [], [], []
    for i in range(1,5):
        counts = {"forward":i,"backward":i,"fallback":0}
        cand_steps.append({"loss":1.,"grad_norm":2.,"wall_ms":10.,"calls":counts})
        ref_steps.append({"loss":1.,"grad_norm":2.,"wall_ms":10.,"calls":dict.fromkeys(counts,0)})
        a = 100*i
        for label,start,end in ((f"llama-pair-step-{i}",a,a+90),(f"heir-final-rms-forward-{i}",a+10,a+20),
                                (f"heir-final-rms-backward-{i}",a+40,a+60)):
            markers.append({"Function":label,"Process_Id":"7","Domain":"MARKER_CORE_RANGE_API",
                            "Start_Timestamp":start,"End_Timestamp":end})
        for name,time in (("heir_rms",a+11),("rmsnorm_bwd_tuned",a+41),("rmsnorm_bwd_finalize_tuned",a+45)):
            kernels.append({"Kernel_Name":name,"Agent_Id":"Agent 2","Dispatch_Id":time,
                            "Start_Timestamp":time,"End_Timestamp":time+1})
    reference.update(arm="reference",profiled=False,steps=ref_steps,calls=ref_steps[-1]["calls"])
    cand = {**reference,"arm":"candidate","steps":cand_steps,"calls":cand_steps[-1]["calls"],"artifact":{}}
    traced = {**cand,"profiled":True}
    proof = compare(reference,cand,traced,markers,kernels,"7")
    assert proof["pilot_passed"] and not proof["production_eligible"]
    kernels[-1]["Kernel_Name"] = "unrelated"
    with pytest.raises(ValueError,match="wrong forward or native backward dispatch"):
        compare(reference,cand,traced,markers,kernels,"7")
    recipe = {"seq_length":256,"train_iters":4,"seed":8671,"route":"fallback"}
    for r in (reference,cand,traced):
        r["recipe"] = recipe
    for i,s in enumerate(cand_steps,1):
        s["calls"].update(forward=0,backward=0,fallback=i)
    for m in markers:
        m["Function"] = m["Function"].replace("-forward-","-fallback-")
    markers = [m for m in markers if "-backward-" not in m["Function"]]
    kernels = [k for k in kernels if k["Kernel_Name"]=="heir_rms"]
    for k in kernels:
        k["Kernel_Name"] = "rmsnorm_fwd_tuned"
    proof = compare(reference,cand,traced,markers,kernels,"7")
    assert proof["pilot_passed"] and proof["steps"][0]["native_fallback"]=="rmsnorm_fwd_tuned"
    kernels[-1]["Kernel_Name"] = "heir_rms"
    with pytest.raises(ValueError,match="wrong native fallback dispatch"):
        compare(reference,cand,traced,markers,kernels,"7")
