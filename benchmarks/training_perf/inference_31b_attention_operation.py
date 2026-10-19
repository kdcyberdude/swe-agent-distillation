"""Compare native and native-segment q5 attention on retained actual31B BF16."""
import argparse
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run,sha,validate_device_identity


def serving_pages(key,value):
    import torch
    assert key.shape == value.shape and key.shape[1:] == (2048,)
    length = len(key); padding = (-length)%32
    packed = torch.empty(((length+padding)//32,4,32,1024),dtype=key.dtype,device=key.device)
    k,v = packed.transpose(1,2).split(512,dim=-1)
    for target,source in ((k,key),(v,value)):
        padded = torch.cat((source,source.new_full((padding,2048),float('nan'))))
        target.copy_(padded.reshape(-1,32,4,512))
    return k,v


def reference_selected(query,key,value,positions,meta):
    import torch
    heads,kv,width = (meta[k] for k in ('num_heads','num_kv_heads','head_size'))
    if (query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16
            or query.shape != (len(positions),heads*width) or key.shape != value.shape
            or key.shape[1] != kv*width or heads%kv or min(positions) < 0 or max(positions) >= len(key)):
        raise ValueError('Require the same represented selected BF16 GQA rows and all valid KV')
    if not all(torch.isfinite(x).all() for x in (query,key,value)):
        raise ValueError('Nonfinite original represented attention input')
    q = query.double().reshape(len(query),kv,heads//kv,width).permute(1,2,0,3)
    k = key.double().reshape(len(key),kv,width).permute(1,0,2)[:,None]
    v = value.double().reshape(len(value),kv,width).permute(1,0,2)[:,None]
    scores = q@k.transpose(-2,-1)*meta['scale']
    cap = meta['logits_soft_cap']
    if cap: scores = torch.tanh(scores/cap)*cap
    mask = torch.arange(len(key))[None] <= torch.tensor(positions)[:,None]
    left,right = meta['sliding_window']; assert right in (-1,0)
    if left >= 0: mask &= torch.arange(len(key))[None] >= torch.tensor(positions)[:,None]-left
    return (scores.masked_fill(~mask,float('-inf')).softmax(-1)@v).permute(2,0,1,3).reshape(len(query),heads*width)


def worker(capture,reference,output):
    import torch
    from safetensors.torch import load_file,save_file
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    from inference_adk_qat_decode_probe import graph_call,timings
    from inference_31b_query5_segments import build
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
    assert visible.startswith('GPU-') and ',' not in visible
    prop = torch.cuda.get_device_properties(0); validate_device_identity(prop,visible)
    manifest = json.loads((capture/'manifest.json').read_text())
    exported = [x for x in manifest['captures'] if x['capture']]
    assert manifest['completed'] and manifest['eager'] and not manifest['MTP'] and len(exported) == 1
    info = exported[0]; tensor_file = capture/'capture/global_attention.safetensors'
    assert sha(tensor_file) == info['tensor_sha256']
    inputs = load_file(tensor_file); meta = info['metadata']
    assert (meta['num_heads'],meta['num_kv_heads'],meta['head_size'],meta['sliding_window']) == (32,4,512,[-1,-1])
    assert inputs['rows'].tolist() == info['rows'] and len(inputs['k']) == len(inputs['v']) == info['tokens']
    mapping = {r:i for i,r in enumerate(info['rows'])}
    candidate = build(unified_attention)
    output.mkdir(exist_ok=False)
    flush = torch.empty(256*1024**2,dtype=torch.uint8,device='cuda')
    reports,saved = [],{}
    for length,count in ((18,5),(32,5),(33,5),(257,5),(8193,5),*((info['tokens'],i) for i in range(1,6))):
        positions = list(range(length-count,length)); chosen = [mapping[r] for r in positions]
        q = inputs['q'][chosen]; k = inputs['k'][:length]; v = inputs['v'][:length]
        exact = reference_selected(q,k,v,positions,meta)
        query = q.reshape(count,32,512).cuda()
        key,value = serving_pages(k.cuda(),v.cuda())
        native_kv_scale = torch.ones((),dtype=torch.float32,device='cuda').expand(1,4)
        cumulative = torch.tensor([0,count],dtype=torch.int32,device='cuda')
        lengths = torch.tensor([length],dtype=torch.int32,device='cuda')
        table = torch.arange(len(key),dtype=torch.int32,device='cuda')[None]
        scratch = dict(seq_threshold_3D=128,num_par_softmax_segments=16,
            softmax_segm_output=torch.empty((count,32,16,512),dtype=torch.float32,device='cuda'),
            softmax_segm_max=torch.empty((count,32,16),dtype=torch.float32,device='cuda'),
            softmax_segm_expsum=torch.empty((count,32,16),dtype=torch.float32,device='cuda'))
        eager = {}
        for name,function in (('native',unified_attention),('segments16',candidate)):
            result = torch.empty_like(query)
            def call(function=function,result=result):
                function(q=query,k=key,v=value,out=result,cu_seqlens_q=cumulative,max_seqlen_q=count,
                    seqused_k=lengths,max_seqlen_k=length,softmax_scale=meta['scale'],causal=True,
                    window_size=(-1,-1),block_table=table,softcap=meta['logits_soft_cap'],
                    q_descale=None,k_descale=native_kv_scale,v_descale=native_kv_scale,
                    kv_quant_mode=unified_attention.__globals__['KVQuantMode'].NONE,**scratch)
                return result
            eager[name] = call
        modes = dict(eager=eager,cuda_graph={n:graph_call(f) for n,f in eager.items()})
        errors,difference,identical,outliers = {},{},{},{}
        label = f'L{length}_q{count}'
        for mode,calls in modes.items():
            values = {n:f().reshape(count,-1).cpu() for n,f in calls.items()}
            errors[mode] = {n:metrics(exact,x) for n,x in values.items()}
            difference[mode] = error_metrics(values['native'].double(),values['segments16'])
            identical[mode] = torch.equal(values['native'],values['segments16'])
            for name,x in values.items():
                top = (x.double()-exact).abs().flatten().topk(16)
                outliers[mode+'.'+name] = [dict(query_position=positions[int(i)//16384],column=int(i)%16384,
                    reference=float(exact.flatten()[i]),actual=float(x.flatten()[i]),absolute_error=float(e))
                    for e,i in zip(top.values,top.indices,strict=True)]
                saved[label+'.'+mode+'.'+name] = x
        passed = all(e['passed'] for mode in errors.values() for e in mode.values())
        passed &= all(d['normalized_RMS_error'] <= .015625 for d in difference.values())
        if count != 5: passed &= all(identical.values())
        measured = {mode:timings(calls,flush) for mode,calls in modes.items()} if passed and count == 5 else {}
        medians = {mode:{name:{state:statistics.median(x['GPU_ms'] for x in samples)
            for state,samples in states.items()} for name,states in backends.items()} for mode,backends in measured.items()}
        row = dict(label=label,passed=bool(passed),errors=errors,candidate_to_native=difference,
            native_candidate_bytes_equal=identical,largest_errors=outliers,
            original_captured_prefill_output_FP64=metrics(exact,inputs['output'][chosen]),
            timings=measured,median_GPU_ms=medians)
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
        save_file(saved,output/'sampled_outputs.safetensors')
        if not passed: raise RuntimeError('Declared actual31B FP64/native operation gate failed')
        del modes,eager,key,value,query
    report = dict(passed=len(reports)==10 and all(r['passed'] for r in reports),cases=reports,
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],
        capture_manifest_sha256=sha(capture/'manifest.json'),capture_tensor_sha256=sha(tensor_file),
        sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors'),
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        serving_KV_view_strides=[131072,1024,32768,1],native_BF16_KV_descale_views_supplied=True,
        scope='Actual31B eager firstglobal5 Q/K/V, all valid fresh-prefix KV/selected postnorm/RoPE query rows. '
        'Native versus same native16-segment M16 q5 singleton host dispatch,32Q/4KV/global512/page32. '
        'Same represented CPU FP64, existing2u RMS/16u excess-output and4u native-difference limits; '
        'q1/2/3/4 guards byte exact. Native physicalB,H,N,2D interleaved KV and expanded scalar '
        'K/V descale views passed unchanged with KVQuantMode.NONE, matching actual backend arguments. '
        'Short page-boundary/257/8193/31489 contexts; NaN unused page slots. '
        'Ten alternating eager/graph warm/256MiBevicted timings after gates, largest16 outliers retained. '
        'Original captured prefill outputs are diagnostic because their query grouping differs. '
        'No model integration, compiledMTP response/full quality/task-quality/MFU/whole-job-energy claim.')
    (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path); parser.add_argument('--capture',type=Path); parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True); args = parser.parse_args()
    if args.worker: worker(args.capture,args.reference,args.output)
    else: run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
