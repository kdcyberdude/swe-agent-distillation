"""Qualify the M32 tile for short/long requests sharing one prefill batch."""
import argparse
import json
import os
from pathlib import Path

from inference_adk_qat_attention_probe import run,sha,validate_device_identity
from inference_adk_qat_prefill_reuse import build


def query_layout(lengths,counts):
    if len(lengths)!=len(counts) or not lengths or any(type(n) is not int or type(q) is not int or not 1<=q<=n<=32768 for n,q in zip(lengths,counts)):
        raise ValueError('Require valid original contexts and nonempty query groups')
    rows=[];cu=[0];samples=[];groups=[]
    for length,count in zip(lengths,counts):
        start=len(rows);rows.extend(range(length-count,length));cu.append(len(rows))
        offsets=list(range(count)) if count<=5 else sorted({(count-1)*i//7 for i in range(8)})
        groups.append((len(samples),len(offsets)))
        samples.extend(start+i for i in offsets)
    return rows,cu,samples,groups


def worker(capture,reference,output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from inference_adk_qat_attention_numeric import reference as fp64_reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call
    from inference_adk_qat_numeric import error_metrics
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one admitted GPU UUID')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)
    manifest=json.loads((capture/'manifest.json').read_text());control=json.loads((reference/'audit.json').read_text())
    if (not control['passed'] or sha(capture/'manifest.json')!=control['original_capture_manifest_sha256'] or
            sha(capture/'projection_inputs.safetensors')!=control['original_capture_tensor_sha256']):
        raise ValueError('Original represented capture/control changed')
    name,metadata=next((name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1)
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as file:
        q0,k0,v0=[file.get_tensor(name+'.'+part) for part in ('q','k','v')]
    if len(k0)!=31485 or tuple(k0.shape)!=(31485,512):raise ValueError('Require original full global512 capture')
    output.mkdir(exist_ok=False);candidate=build(unified_attention);saved={};reports=[]
    page_count=(len(k0)+15)//16
    def pages(value):
        value=torch.cat([value,value.new_full(((-len(value))%16,512),float('nan'))])
        return value.reshape(-1,16,1,512).cuda().repeat(6,1,1,1)
    cache=torch.empty((6*page_count,2,16,1,512),dtype=torch.bfloat16,device='cuda')
    cache[:,0].copy_(pages(k0));cache[:,1].copy_(pages(v0))
    k,v=cache[:,0],cache[:,1]
    table=torch.arange(6*page_count,dtype=torch.int32,device='cuda').reshape(6,page_count)
    for label,lengths,counts in [('threshold64',[17,31,64,257],[1,2,3,64]),
                                ('short_and_31k',[17,31,64,257,31422,31485],[1,2,3,5,64,1024])]:
        rows,cu,samples,groups=query_layout(lengths,counts);rows=torch.tensor(rows);selected=torch.tensor(samples)
        maximum=max(lengths);reference_rows=rows[selected]
        exact=fp64_reference(q0[:maximum],k0[:maximum],v0[:maximum],reference_rows,metadata)
        saved[label+'.FP64']=exact;saved[label+'.sampled_original_rows']=reference_rows
        q_buffer=torch.full((len(rows),10,512),float('nan'),dtype=torch.bfloat16,device='cuda')
        q=q_buffer[:,:8];q.copy_(q0[rows].reshape(-1,8,512))
        cu=torch.tensor(cu,dtype=torch.int32,device='cuda')
        sizes=torch.tensor(lengths,dtype=torch.int32,device='cuda');eager={}
        for backend,function in [('native',unified_attention),('candidate',candidate)]:
            value=torch.empty_like(q)
            def call(function=function,value=value):
                function(q=q,k=k,v=v,out=value,cu_seqlens_q=cu,max_seqlen_q=max(counts),
                    seqused_k=sizes,max_seqlen_k=maximum,softmax_scale=metadata['scale'],causal=True,
                    window_size=(-1,-1),block_table=table[:len(counts)],softcap=metadata['logits_soft_cap'],
                    q_descale=None,k_descale=None,v_descale=None)
                return value
            eager[backend]=call
        modes=dict(eager=eager,cuda_graph={backend:graph_call(call) for backend,call in eager.items()})
        errors={};whole_equal={};passed=True
        for mode,calls in modes.items():
            whole={backend:call() for backend,call in calls.items()}
            if not all(bool(torch.isfinite(value).all()) for value in whole.values()):raise ValueError('Nonfinite full mixed output')
            whole_equal[mode]=torch.equal(whole['native'],whole['candidate'])
            partial={backend:value[selected.cuda()].reshape(len(selected),-1).cpu() for backend,value in whole.items()}
            errors[mode]=[]
            for start,count in groups:
                part={backend:metrics(exact[start:start+count],value[start:start+count]) for backend,value in partial.items()}
                part['candidate_to_native']=error_metrics(partial['native'][start:start+count].double(),partial['candidate'][start:start+count])
                passed &= all(part[backend]['passed'] for backend in whole)
                passed &= part['candidate_to_native']['normalized_RMS_error']<=.015625
                errors[mode].append(part)
            saved.update({label+'.'+mode+'.'+backend:value for backend,value in partial.items()})
        report=dict(label=label,passed=bool(passed),lengths=lengths,query_counts=counts,queries=len(rows),
            full_outputs_finite=True,full_output_bit_equality_diagnostic=whole_equal,per_context_FP64_errors=errors,
            query_strides=list(q.stride()),key_strides=list(k.stride()),value_strides=list(v.stride()))
        reports.append(report)
        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
        save_file(saved,output/'sampled_outputs.safetensors')
        if not passed:raise RuntimeError('Original per-context FP64 budget failed for mixed batch')
        del modes,eager,whole,partial,q,q_buffer,cu,sizes
    result=dict(passed=len(reports)==2 and all(r['passed'] for r in reports),cases=reports,
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        scope='Mixed global forward operation correctness only. Original represented controlled-retrieval inputs, '
        'independent interleaved KV pages and strided Q with NaN unused slots; original per-context FP64 budgets, complete-output finite/equality diagnostics. '
        'Native kernels/BF16/masks/softmax unchanged; M32 host policy when max_query>=64. '
        'Short requests share the same larger-query batch. No timings, task accuracy, model/server or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
