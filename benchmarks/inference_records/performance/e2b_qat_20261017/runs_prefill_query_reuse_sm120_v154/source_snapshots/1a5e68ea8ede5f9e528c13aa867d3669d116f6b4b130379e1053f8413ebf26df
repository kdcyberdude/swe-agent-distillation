"""Original31K KV, real8192-query chunks: native versus query-tile reuse."""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run,sha,validate_device_identity
from inference_adk_qat_prefill_reuse import build,cpu_controls


def worker(capture,reference,output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from inference_adk_qat_attention_numeric import reference as fp64_reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call,timings
    from inference_adk_qat_numeric import error_metrics
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one admitted GPU UUID')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)
    manifest=json.loads((capture/'manifest.json').read_text());control=json.loads((reference/'audit.json').read_text())
    if (not control['passed'] or sha(capture/'manifest.json')!=control['original_capture_manifest_sha256'] or
            sha(capture/'projection_inputs.safetensors')!=control['original_capture_tensor_sha256']):
        raise ValueError('Original full controlled-retrieval capture/control changed')
    name,metadata=next((name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1)
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as file:
        q0,k0,v0=[file.get_tensor(name+'.'+part) for part in ('q','k','v')]
    n=len(k0)
    if n!=31485 or tuple(k0.shape)!=(31485,512):raise ValueError('Require original31485x512 global KV')
    output.mkdir(exist_ok=False)
    backends=dict(native=unified_attention,tile32_w4=build(unified_attention,32,4),tile64_w8=build(unified_attention,64,8))
    sample_rows=torch.linspace(n-2048,n-1,64,dtype=torch.float64).round().long()
    exact=fp64_reference(q0,k0,v0,sample_rows,metadata)
    save_file({'rows':sample_rows,'FP64':exact},output/'prefill_FP64.safetensors')
    def pages(value):
        value=torch.cat([value,value.new_full(((-len(value))%16,512),float('nan'))])
        return value.reshape(-1,16,1,512).cuda().repeat(8,1,1,1)
    k,v=pages(k0),pages(v0);page_count=(n+15)//16
    table=torch.arange(8*page_count,dtype=torch.int32,device='cuda').reshape(8,page_count)
    flush=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda');saved={};reports=[]
    def check(label,contexts,count,length,rows,expected,performance):
        q=q0[length-count:length].reshape(-1,8,512).repeat(contexts,1,1).cuda()
        cu=torch.arange(contexts+1,dtype=torch.int32,device='cuda')*count
        sizes=torch.full((contexts,),length,dtype=torch.int32,device='cuda');eager={}
        for backend,function in backends.items():
            value=torch.empty_like(q)
            def call(function=function,value=value):
                function(q=q,k=k,v=v,out=value,cu_seqlens_q=cu,max_seqlen_q=count,
                    seqused_k=sizes,max_seqlen_k=length,softmax_scale=metadata['scale'],causal=True,
                    window_size=(-1,-1),block_table=table[:contexts],softcap=metadata['logits_soft_cap'],
                    q_descale=None,k_descale=None,v_descale=None)
                return value
            eager[backend]=call
        modes=dict(eager=eager,cuda_graph={backend:graph_call(call) for backend,call in eager.items()})
        errors={};measured={};identical={}
        selection=torch.cat([rows-(length-count)+i*count for i in range(contexts)])
        expected=expected.repeat(contexts,1)
        for mode,calls in modes.items():
            samples={backend:call()[selection.cuda()].reshape(len(selection),-1).cpu() for backend,call in calls.items()}
            errors[mode]={backend:metrics(expected,value) for backend,value in samples.items()}
            errors[mode]['candidate_to_native']={backend:error_metrics(samples['native'].double(),value) for backend,value in samples.items() if backend!='native'}
            identical[mode]={backend:torch.equal(samples['native'],value) for backend,value in samples.items() if backend!='native'}
            saved.update({label+'.'+mode+'.'+backend:value for backend,value in samples.items()})
        passed=all(errors[mode][backend]['passed'] for mode in modes for backend in backends)
        passed &= all(e['normalized_RMS_error']<=.015625 for mode in errors.values() for e in mode['candidate_to_native'].values())
        if passed and performance:
            for mode,calls in modes.items():measured[mode]=timings(calls,flush)
        report=dict(label=label,passed=bool(passed),contexts=contexts,queries=contexts*count,
            query_count_per_context=count,context=length,unique_original_sample_rows=len(rows),
            errors=errors,native_bit_equality_diagnostic=identical,timings=measured,
            medians={mode:{backend:{state:statistics.median(x['GPU_ms'] for x in values)
                for state,values in states.items()} for backend,states in records.items()} for mode,records in measured.items()})
        reports.append(report)
        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
        save_file(saved,output/'sampled_outputs.safetensors')
        if not passed:raise RuntimeError('Original represented-input FP64 computation gate failed: '+label)
        del modes,eager;gc.collect()
    check('four31k_contexts_q2048',4,2048,n,sample_rows,exact,True)
    rows=sample_rows[sample_rows>=n-1024]
    check('eight31k_contexts_q1024',8,1024,n,rows,exact[sample_rows>=n-1024],True)
    for length in (64,257):
        rows=torch.arange(length-64,length)
        expected=fp64_reference(q0[:length],k0[:length],v0[:length],rows,metadata)
        check('causal_boundary_context'+str(length),1,64,length,rows,expected,False)
    result=dict(passed=len(reports)==4 and all(r['passed'] for r in reports),cases=reports,
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        scope='Forward global prefill operation only, not ADK/full-model performance. '
        'Original controlled-retrieval Q/K/V and31485-token contexts;4x2048 or8x1024 real consecutive tail queries, '
        '8192 queries total and physically separate BF16 KV pages, no padded-query work credit. '
        'Native JIT kernels/FP32 accumulations/masks/softmax unchanged; only host query tile32/4warps or64/8warps '
        'when max_query>=64 and global512. CPU FP64 original sampled rows/all original keys, unchanged V31 budget. '
        '64-token causal/page boundaries, NaNs in unused tail slots. Eager/graph10 alternating warm/evicted calls. '
        'Byte differences are diagnostic; no precision change, quality, MFU, serving or hardware-ceiling qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--cpu-controls',type=Path);parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.cpu_controls:print(json.dumps(cpu_controls(args.cpu_controls)))
    elif args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
