"""Capture and replay real SGLang MLA prefix commit followed by ROCm decode."""
import argparse
import ctypes
from contextlib import nullcontext
from hashlib import sha256
import inspect
import json
from pathlib import Path

from judge import digest, ordered_kernels, save
from primus_row_judge import build_kernel, dispatch, hip_device
from row_ir import bind_paged_commit, check_kv_handoff, emit_row


CASES = (
    {"case":"development","shape":[3,16,12,16],"offsets":[0,3,6,7],"indices":[5,1,7,5,9,3,2],
     "last":[4,16,10],"before":[34,47,10],"commit":[2,1,0],"loc":[[114,115,80],[63,114,0],[80,81,82]],"seed":332},
    {"case":"holdout","shape":[4,16,16,16],"offsets":[0,2,6,8,9],"indices":[8,1,8,14,6,3,7,5,12],
     "last":[1,1,16,1],"before":[16,47,32,0],"commit":[1,2,0,1],"loc":[[16,128,111],[111,48,192],[128,128,128],[192,48,3]],"seed":981},
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--pci",required=True)
    p.add_argument("--capture",type=Path)
    p.add_argument("--ab",type=Path)
    p.add_argument("--cross-stream",action="store_true",help="use SGLang LayerDoneCounter for publication")
    args = p.parse_args()
    if bool(args.capture)!=bool(args.ab):
        p.error("--capture and --ab must be supplied together")
    out = args.output.resolve()
    out.mkdir()
    import torch
    from aiter.mla import mla_decode_fwd
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    hip=hip_device(torch,args.pci)
    event_source_sha = None
    if args.cross_stream:
        from sglang.srt.managers.cache_controller import LayerDoneCounter
        event_source_sha = digest(Path(inspect.getfile(LayerDoneCounter)))
    pool_sha, decode_sha = (digest(Path(inspect.getfile(f))) for f in (MLATokenToKVPool,mla_decode_fwd))
    plan={"operations":["prefix_commit"],"waves":2,"width":576}
    reader={**plan,"operations":["paged_prefix","dot_sum","online_max_sum"]}
    frozen, admitted, artifacts = {}, {}, {}
    if args.capture:
        corpus_path=Path(__file__).with_name("cake_handoff_corpus.json" if args.cross_stream else "cake_kvcommit_corpus.json")
        corpus=json.loads(corpus_path.read_text())
        cap,ab=(json.loads(f.read_text()) for f in (args.capture,args.ab))
        if (digest(args.capture)!=corpus["capture_sha256"] or cap["pool_source_sha256"]!=pool_sha
                or cap["native_decode_sha256"]!=decode_sha or cap.get("cross_stream",False)!=args.cross_stream
                or cap.get("event_source_sha256")!=event_source_sha or not ab["passed"] or ab["corpus_sha256"]!=digest(corpus_path)):
            raise RuntimeError("unattested native capture, source or A/B corpus")
        frozen={c["case"]:c for c in cap["cases"]}
        reports={r["id"]:r for r in ab["results"]["candidate"] if r["passes"] and r["accepted"]}
        for item in corpus["cases"]:
            label=item["split"]
            keys=("shape","offsets","indices","last","before","commit","loc")+(("handoff",) if args.cross_stream else ())
            if any(item[k]!=frozen[label][k] for k in keys):
                raise RuntimeError("A/B corpus does not bind the frozen commit")
            admitted[label]=reports[item["id"]]
        modules={}
        for stem,program,symbol,key in (("writer",plan,"heir_mla_commit","source_sha256"),
                                        ("reader",reader,"heir_mla","decode_source_sha256")):
            code=emit_row(program)
            if any(sha256(code.encode()).hexdigest()!=r[key] for r in admitted.values()):
                raise RuntimeError("lowering differs from A/B output")
            mod,fn,artifact=build_kernel(hip,out,code,symbol,stem)
            modules[stem]=mod,fn
            artifacts[stem]=artifact
    scale = 576**-0.5
    layer = RadixAttention(16,576,scale,1,0,v_head_dim=512)
    activities = [torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
    results = []
    for case in CASES:
        batch,h,n,p = case["shape"]
        offsets,indices,last = case["offsets"],case["indices"],case["last"]
        loc,commit = case["loc"],case["commit"]
        draft = len(loc[0])
        rng = torch.Generator().manual_seed(case["seed"])
        initial = (torch.randn(n*p,1,576,generator=rng)*.25).bfloat16()
        x = (torch.randn(batch*draft,1,576,generator=rng)*.25).bfloat16()
        q0 = (torch.randn(batch,h,576,generator=rng)*.25).bfloat16()
        expected = initial.clone()
        logical_tokens, token_ptr, token_indices = [], [0], []
        for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
            size=(b-a-1)*p+last[i]
            tokens=[indices[a+t//p]*p+t%p for t in range(size)]
            if tokens[case["before"][i]:]!=loc[i][:commit[i]]:
                raise RuntimeError("fixture does not append to the captured logical tail")
            for j,slot in enumerate(loc[i][:commit[i]]):
                expected[slot]=x[i*draft+j]
            logical_tokens.append(tokens)
            token_indices.extend(tokens)
            token_ptr.append(len(token_indices))
        ref=[]
        for i,tokens in enumerate(logical_tokens):
            kv=expected[tokens,0].double()
            ref.append(((q0[i].double()@kv.T*scale).softmax(-1)@kv[:,:512]).bfloat16())
        ref=torch.stack(ref)
        pool = MLATokenToKVPool((n-1)*p,p,torch.bfloat16,512,64,1,"cuda",False,dcp_replicated=True)
        cache=pool.get_key_buffer(0)
        if list(cache.shape)!=list(initial.shape):
            raise RuntimeError("unexpected SGLang KV layout")
        x_nope,x_rope=(x[:,:,a:b].contiguous().cuda() for a,b in ((0,512),(512,576)))
        q=q0.cuda()
        loc_arg=torch.tensor(loc,device="cuda",dtype=torch.int64)
        commits=torch.tensor(commit,device="cuda",dtype=torch.int32)
        qo,ko,ki,tail=(torch.tensor(v,device="cuda",dtype=torch.int32) for v in
                       (list(range(batch+1)), token_ptr,token_indices,[1]*batch))
        y=q.new_empty((batch,h,512))
        record={**case,"inputs_sha256":[sha256(t.view(torch.uint8).numpy()).hexdigest() for t in (initial,x,q0)]}

        def native_write():
            pool.set_mla_kv_buffer_prefix_valid(layer,loc_arg,commits,x_nope,x_rope)

        def native_read(kv):
            mla_decode_fwd(q,kv.view(n*p,1,1,576),y,qo,ko,ki,tail,1,
                           page_size=1,nhead_kv=1,sm_scale=scale)

        arms = {"native":(native_write,native_read,"set_mla_kv_buffer","mla_dec_stage1")}
        if frozen:
            original=frozen[case["case"]]
            if any(original.get(k)!=v for k,v in record.items()):
                raise RuntimeError("inputs differ from native capture")
            binding=bind_paged_commit(plan,case["shape"],offsets,indices,last,case["before"],commit,loc)
            if args.cross_stream:
                binding["handoff"]=check_kv_handoff(original["handoff"])
            if binding!=admitted[case["case"]]["binding"]:
                raise RuntimeError("runtime append/decode differs from checked A/B binding")
            write_table=torch.tensor(binding["write_slots"],device="cuda",dtype=torch.int32)
            read_tables=[torch.tensor(v,device="cuda",dtype=torch.int32) for v in (offsets,indices,last)]
            read= binding["decode"]
            ptr=ctypes.c_void_p

            def heir_write():
                dispatch(torch,hip,modules["writer"][1],binding["grid"],binding["block"],
                         *(ptr(t.data_ptr()) for t in (x_nope,x_rope,cache,write_table)))

            def heir_read(kv):
                dispatch(torch,hip,modules["reader"][1],read["grid"],read["block"],
                         *(ptr(t.data_ptr()) for t in (q,kv,y,*read_tables)),ctypes.c_uint(p))

            arms["heir"]=(heir_write,heir_read,"heir_mla_commit","heir_mla")
            record["binding"]=binding
        native_output=None
        for arm,(write_call,read_call,writer,reader_name) in arms.items():
            generation = 3 if case["case"]=="holdout" else 0
            sequence, handles = [], {}
            if args.cross_stream:
                pool.register_layer_transfer_counter(None)
                producer, consumer = torch.cuda.Stream(),torch.cuda.Stream()
                counter = LayerDoneCounter(1)
            trials = range(-1,generation+1) if args.cross_stream else (-1,0)
            for epoch in trials:
                cache.copy_(initial)
                y.fill_(float("nan"))
                torch.cuda.synchronize()
                final = epoch == trials[-1]
                with (torch.profiler.profile(activities=activities) if final else nullcontext()) as profiler:
                    if args.cross_stream and epoch>=0:
                        slot=counter.update_producer()
                        sequence.append(slot)
                        counter.set_consumer(slot)
                        if final and frozen and (binding["handoff"]!={"producer":"producer","consumer":"consumer","layer":0,
                                                                      "epoch":epoch,"slot":slot}
                                                 or counter.consumer_index!=slot):
                            raise RuntimeError("actual event slot/layer/epoch differs from checked handoff")
                        pool.register_layer_transfer_counter(counter)
                        event=counter.events[slot]
                        with torch.cuda.stream(producer):
                            write_call()
                            with torch.profiler.record_function("kv-publish"):
                                event.complete(0)
                        with torch.cuda.stream(consumer):
                            with torch.profiler.record_function("kv-acquire"):
                                kv=pool.get_key_buffer(0)
                            read_call(kv)
                        handle=int(event.load_events[0].cuda_event)
                        if not handle or (slot in handles and handles[slot]!=handle):
                            raise RuntimeError("unstable LayerDoneCounter event identity")
                        handles[slot]=handle
                    else:
                        write_call()
                        read_call(cache)
                    torch.cuda.synchronize()
            trace = out/(f"{case['case']}-{arm}.json" if frozen else case["case"]+".json")
            profiler.export_chrome_trace(str(trace))
            events=json.loads(trace.read_text())["traceEvents"]
            kernels=ordered_kernels(events)
            names=[r["name"] for r in kernels]
            writes=[i for i,s in enumerate(names) if writer in s]
            reads=[i for i,s in enumerate(names) if reader_name in s and writer not in s]
            if len(writes)!=1 or len(reads)!=1 or writes[0]>=reads[0]:
                raise RuntimeError(f"unattested {arm} append/decode order: {names}")
            write,read_dispatch = kernels[writes[0]],kernels[reads[0]]
            streams=[k["args"].get("stream") for k in (write,read_dispatch)]
            if (None in streams or (streams[0]!=streams[1])!=args.cross_stream
                    or write["args"].get("device") is None or write["args"]["device"]!=read_dispatch["args"].get("device")
                    or write["ts"]+write["dur"]>read_dispatch["ts"]):
                raise RuntimeError(f"unattested {arm} append publication")
            if args.cross_stream:
                windows = []
                for label,api in (("kv-publish","hipEventRecord"),("kv-acquire","hipStreamWaitEvent")):
                    interval,=[e for e in events if e["name"]==label and "dur" in e]
                    start,end=interval["ts"],interval["ts"]+interval["dur"]
                    if sum(e["name"]==api and start<=e["ts"]<=end for e in events)!=1:
                        raise RuntimeError(f"missing or duplicate {arm} native {api} in {label}")
                    windows.append((start,end))
                if windows[0][1]>windows[1][0]:
                    raise RuntimeError("event recorded after consumer wait")
                handoff=[["write","producer",0,generation,None],["record","producer",0,generation,slot],
                         ["wait","consumer",0,generation,slot],["read","consumer",0,generation,None]]
                if record.setdefault("handoff",handoff)!=handoff:
                    raise RuntimeError("native and HEIR used different publication metadata")
            cached=cache.cpu()
            torch.testing.assert_close(cached.view(torch.int16),expected.view(torch.int16),atol=0,rtol=0)
            actual=y.cpu()
            torch.testing.assert_close(actual,ref,atol=.01,rtol=.01)
            cache_sha=sha256(cached.view(torch.uint8).numpy()).hexdigest()
            if frozen and cache_sha!=original["cache_sha256"]:
                raise RuntimeError("cache bytes differ from frozen native capture")
            if arm=="native":
                native_output=actual
            else:
                torch.testing.assert_close(actual,native_output,atol=.01,rtol=.01)
            metrics={"trace_sha256":digest(trace),"symbols":names,"cache_bitwise":True,"same_stream":not args.cross_stream,
                     "cache_sha256":cache_sha,"max_abs":float((actual.float()-ref.float()).abs().max()),
                     "device_sum_us":sum(k["dur"] for k in kernels)}
            if args.cross_stream:
                metrics.update(streams=streams,ring_slots=sequence,record_wait_attested=True)
            if frozen:
                record[arm]=metrics
            else:
                record.update(metrics,native_read_page_size=1)
        results.append(record)
    if frozen:
        for module,_ in modules.values():
            if hip.hipModuleUnload(module):
                raise RuntimeError("HIP unload failed")
    save(out/"result.json",{"scope":"real SGLang MLA pool and AITER decode on synthetic BF16 inputs",
                            "cases":results,"pci":args.pci,"pool_source_sha256":pool_sha,"cross_stream":args.cross_stream,
                            "event_source_sha256":event_source_sha,"native_decode_sha256":decode_sha,
                            "artifacts":artifacts,"eligible":False,"machine_verified":False})


if __name__ == "__main__":
    main()
