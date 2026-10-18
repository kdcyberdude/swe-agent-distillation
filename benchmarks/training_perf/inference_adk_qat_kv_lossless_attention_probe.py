"""Exact-load native attention operation screen, with no serving integration."""
import argparse
import ast
import gc
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run,sha,validate_device_identity
from inference_adk_qat_kv_lossless_attention import build,transform


def cpu_controls(path):
    source=path.read_text();derived=transform(source);ast.parse(derived)
    try:transform(source+'\n# changed\n')
    except ValueError:pass
    else:raise ValueError('Changed native source accepted')
    return dict(passed=True,complete_native_AST_restored=True,changed_source_rejected=True)


def calls(q,k,v,packed_k,packed_v,k_meta,v_meta,table,lengths,counts,metadata,native,candidate):
    import torch
    cu=torch.tensor([0,*torch.tensor(counts).cumsum(0).tolist()],dtype=torch.int32,device=q.device)
    sizes=torch.tensor(lengths,dtype=torch.int32,device=q.device);scratch={}
    if max(counts)==1:
        scratch=dict(seq_threshold_3D=128,num_par_softmax_segments=16,
            softmax_segm_output=torch.empty((len(q),8,16,512),dtype=torch.float32,device=q.device),
            softmax_segm_max=torch.empty((len(q),8,16),dtype=torch.float32,device=q.device),
            softmax_segm_expsum=torch.empty((len(q),8,16),dtype=torch.float32,device=q.device))
    result={}
    for name,function,key,value,extra in [('native',native,k,v,{}),('packed',candidate,packed_k,packed_v,dict(K_meta=k_meta,V_meta=v_meta))]:
        output=torch.empty_like(q)
        def call(function=function,key=key,value=value,extra=extra,output=output):
            function(q=q,k=key,v=value,out=output,cu_seqlens_q=cu,max_seqlen_q=max(counts),
                seqused_k=sizes,max_seqlen_k=max(lengths),softmax_scale=metadata['scale'],causal=True,
                window_size=(-1,-1),block_table=table,softcap=metadata['logits_soft_cap'],
                q_descale=None,k_descale=None,v_descale=None,**scratch,**extra)
            return output
        result[name]=call
    return result


def worker(capture,reference,output):
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from inference_adk_qat_attention_numeric import reference as fp64_reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call,timings
    from inference_adk_qat_kv_lossless import encode
    from inference_adk_qat_short3d_probe import query_rows
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one admitted GPU UUID')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)
    manifest=json.loads((capture/'manifest.json').read_text());control=json.loads((reference/'audit.json').read_text())
    if (not control['passed'] or sha(capture/'manifest.json')!=control['original_capture_manifest_sha256'] or
            sha(capture/'projection_inputs.safetensors')!=control['original_capture_tensor_sha256']):
        raise ValueError('Original controlled retrieval capture or FP64 control changed')
    name,metadata=next((name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1)
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as file:
        q0,k0,v0=[file.get_tensor(name+'.'+part) for part in ('q','k','v')]
    n=len(k0)
    if n!=31485 or tuple(k0.shape)!=(31485,512):raise ValueError('Require the complete original global capture')
    output.mkdir(exist_ok=False);candidate=build(unified_attention,output)
    tail=torch.arange(n-64,n);exact=fp64_reference(q0,k0,v0,tail,metadata)
    save_file({'rows':tail,'FP64':exact},output/'tail_FP64.safetensors')
    page_count=(n+15)//16
    def pages(value,copies):
        # Invalid physical tail slots contain NaNs to catch accidental reads.
        value=torch.cat([value,value.new_full(((-len(value))%16,512),float('nan'))])
        payload,meta=encode(value.view(torch.uint16).numpy())
        original=value.reshape(-1,16,1,512).cuda().repeat(copies,1,1,1)
        packed=torch.from_numpy(payload).view(torch.bfloat16).reshape(-1,16,1,512).cuda().repeat(copies,1,1,1)
        return original,packed,torch.from_numpy(meta).cuda().repeat(copies)
    k,pk,km=pages(k0,128);v,pv,vm=pages(v0,128)
    table=torch.arange(128*page_count,dtype=torch.int32,device='cuda').reshape(128,page_count)
    flush=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda');reports=[];saved={}
    def check(label,lengths,counts,query,key,value,packed_key,packed_value,key_meta,value_meta,blocks,expected,performance):
        eager=calls(query,key,value,packed_key,packed_value,key_meta,value_meta,blocks,lengths,counts,metadata,unified_attention,candidate)
        modes=dict(eager=eager,cuda_graph={backend:graph_call(call) for backend,call in eager.items()})
        errors={};measured={};identical={}
        for mode,backends in modes.items():
            samples={backend:call().reshape(len(query),-1).cpu() for backend,call in backends.items()}
            errors[mode]={backend:metrics(expected,sample) for backend,sample in samples.items()}
            identical[mode]=torch.equal(samples['native'],samples['packed'])
            saved.update({label+'.'+mode+'.'+backend:sample for backend,sample in samples.items()})
            if performance:measured[mode]=timings(backends,flush)
        passed=all(e['passed'] for mode in errors.values() for e in mode.values()) and all(identical.values())
        row=dict(label=label,passed=passed,exact_native_output=identical,contexts=len(lengths),queries=len(query),
            min_context=min(lengths),max_context=max(lengths),query_counts=sorted(set(counts)),errors=errors,timings=measured,
            medians={mode:{backend:{state:statistics.median(x['GPU_ms'] for x in values)
                for state,values in states.items()} for backend,states in backends.items()} for mode,backends in measured.items()})
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        save_file(saved,output/'sampled_outputs.safetensors')
        if not passed:raise RuntimeError('Unchanged FP64 budget or native bit equality failed: '+label)
        del modes,eager;gc.collect()
    for count in (1,2,3,5):
        lengths=[n-64+count+(i%(65-count)) for i in range(128)];counts=[count]*128
        rows=torch.tensor(query_rows(lengths,counts))
        check('near32k_q'+str(count),lengths,counts,q0[rows].reshape(-1,8,512).cuda(),k,v,pk,pv,km,vm,table,exact[rows-(n-64)],True)
    lengths=[17,18,31,32,33,255,256,257];counts=[2,5,3,2,5,3,2,5]
    rows=torch.tensor(query_rows(lengths,counts));expected=fp64_reference(q0,k0,v0,rows,metadata)
    check('ragged_boundaries',lengths,counts,q0[rows].reshape(-1,8,512).cuda(),k,v,pk,pv,km,vm,table[:len(lengths)],expected,False)
    negative=torch.full((5,8,512),-1.,dtype=torch.bfloat16,device='cuda')
    ones,po,mo=pages(torch.ones((18,512),dtype=torch.bfloat16),1)
    blocks=torch.tensor([[0,1]],dtype=torch.int32,device='cuda')
    check('negative_logits_and_NaN_tail',[18],[5],negative,ones,ones,po,po,mo,mo,blocks,torch.ones((5,4096),dtype=torch.float64),False)
    result=dict(passed=all(r['passed'] for r in reports),cases=reports,GPU_UUID=visible,GPU_name=prop.name,
        capability=[prop.major,prop.minor],max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        generated_native_derivative_sha256=sha(output/'generated_lossless_attention.py'),
        scope='Global forward operation only: pinned native attention with exact compressed K/V loads. '
        'Native host policy, masks, dot/softmax/reduction source AST unchanged. Controlled-retrieval original inputs, '
        '128 physically disjoint31422..31485 contexts; not ADK actors. Native output bit equality and original FP64 budget. '
        'CPU cache encoding excludes writer cost. Native strides plus metadata save no allocated VRAM. '
        'Ragged causal boundaries and NaNs in masked physical tail slots; eager/graph10 alternating warm/evicted calls. '
        'No full model, task accuracy, sustained MFU or serving integration claim.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--cpu-controls',type=Path);parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.cpu_controls:print(json.dumps(cpu_controls(args.cpu_controls)))
    elif args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
