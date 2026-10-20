"""Native versus M32 global three-query groups on represented original31K KV."""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics

from inference_adk_qat_attention_probe import run,sha,validate_device_identity
from inference_adk_qat_query3_tile import build


def calls(query,key,value,table,lengths,counts,metadata,native,candidate):
    import torch
    cumulative=torch.tensor([0,*torch.tensor(counts).cumsum(0).tolist()],dtype=torch.int32,device=query.device)
    sizes=torch.tensor(lengths,dtype=torch.int32,device=query.device)
    scratch=dict(seq_threshold_3D=128,num_par_softmax_segments=16,
        softmax_segm_output=torch.empty((len(query),8,16,512),dtype=torch.float32,device=query.device),
        softmax_segm_max=torch.empty((len(query),8,16),dtype=torch.float32,device=query.device),
        softmax_segm_expsum=torch.empty((len(query),8,16),dtype=torch.float32,device=query.device))
    backends={}
    for name,function in (('native',native),('query3_M32',candidate)):
        output=torch.empty_like(query)
        def call(function=function,output=output):
            function(q=query,k=key,v=value,out=output,cu_seqlens_q=cumulative,max_seqlen_q=max(counts),
                seqused_k=sizes,max_seqlen_k=max(lengths),softmax_scale=metadata['scale'],causal=True,
                window_size=(-1,-1),block_table=table,softcap=metadata['logits_soft_cap'],
                q_descale=None,k_descale=None,v_descale=None,**scratch)
            return output
        backends[name]=call
    return backends


def worker(capture,reference,output):
    import torch
    from safetensors.torch import load_file,save_file
    from inference_adk_qat_attention_numeric import reference as fp64_reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call,timings
    from inference_adk_qat_numeric import error_metrics
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:
        raise ValueError('Require one explicit admitted GPU UUID')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)
    manifest=json.loads((capture/'manifest.json').read_text())
    control=json.loads((reference/'audit.json').read_text())
    if (not control['passed'] or sha(capture/'manifest.json')!=control['original_capture_manifest_sha256']
            or sha(capture/'projection_inputs.safetensors')!=control['original_capture_tensor_sha256']):
        raise ValueError('Original represented-input capture/control changed')
    inputs=load_file(capture/'projection_inputs.safetensors')
    globals_=[(name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1]
    if len(globals_)!=1:
        raise ValueError('Require one complete original global capture')
    name,metadata=globals_[0]
    q0,k0,v0=[inputs[name+'.'+part] for part in ('q','k','v')]
    n=len(k0)
    if n!=31485 or (metadata['head_size'],metadata['num_heads'],metadata['num_kv_heads'])!=(512,8,1):
        raise ValueError('Require the original31485-token global512/8Q/1KV capture')
    tail=torch.arange(n-64,n)
    exact=fp64_reference(q0,k0,v0,tail,metadata)
    output.mkdir(exist_ok=False)
    save_file({'rows':tail,'FP64':exact},output/'tail_FP64.safetensors')
    candidate=build(unified_attention)
    page_count=(n+15)//16
    def pages(value):
        padded=torch.cat([value,value.new_full((page_count*16-n,512),float('nan'))])
        return padded.reshape(page_count,16,1,512).repeat(128,1,1,1).cuda()
    key,value=pages(k0),pages(v0)
    table=torch.arange(128*page_count,dtype=torch.int32,device='cuda').reshape(128,page_count)
    flush=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda')
    reports,saved=[],{}
    def check(label,lengths,counts,query,key,value,blocks,expected,performance):
        eager=calls(query,key,value,blocks,lengths,counts,metadata,unified_attention,candidate)
        modes=dict(eager=eager,cuda_graph={backend:graph_call(call) for backend,call in eager.items()})
        errors,identical,measured={},{},{}
        eager_words={}
        for mode,backends in modes.items():
            samples={backend:call().reshape(len(query),-1).cpu() for backend,call in backends.items()}
            for backend, sample in samples.items():
                assert bool(torch.isfinite(sample).all()), (label, mode, backend)
                words = sample.view(torch.int16)
                if mode == 'eager':
                    eager_words[backend] = words.clone()
                else:
                    assert torch.equal(eager_words[backend], words), (label, backend, 'own graph/eager words')
            assert torch.cuda.max_memory_reserved() <= 12 * 2**30, 'Original12GiB operation bound'
            errors[mode]={backend:metrics(expected,sample) for backend,sample in samples.items()}
            errors[mode]['candidate_to_native']=error_metrics(samples['native'].double(),samples['query3_M32'])
            identical[mode]=torch.equal(samples['native'],samples['query3_M32'])
            saved.update({label+'.'+mode+'.'+backend:sample for backend,sample in samples.items()})
        passed=all(errors[mode][backend]['passed'] for mode in modes for backend in eager)
        passed &= all(errors[mode]['candidate_to_native']['normalized_RMS_error']<=.015625 for mode in modes)
        # Numerical qualification always precedes operation timing.
        if passed and performance:
            measured={mode:timings(backends,flush) for mode,backends in modes.items()}
        row=dict(label=label,passed=bool(passed),contexts=len(lengths),queries=len(query),
            all_full_outputs_finite=True,own_graph_eager_words_exact=True,
            min_context=min(lengths),max_context=max(lengths),query_counts=sorted(set(counts)),
            errors=errors,native_bit_equality_diagnostic=identical,timings=measured,
            medians={mode:{backend:{state:statistics.median(x['GPU_ms'] for x in values)
                for state,values in states.items()} for backend,states in backends.items()} for mode,backends in measured.items()})
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        save_file(saved,output/'sampled_outputs.safetensors')
        if not passed:
            raise RuntimeError('Unchanged prospective FP64/BF16 computation budget failed: '+label)
        del modes,eager
        gc.collect()
    for count in (1,2,4,5):
        lengths=[n-64+count+(i%(65-count)) for i in range(8)]
        rows=torch.tensor([r for length in lengths for r in range(length-count,length)])
        check('native_guard_q'+str(count),lengths,[count]*8,q0[rows].reshape(-1,8,512).cuda(),
            key,value,table[:8],exact[rows-(n-64)],False)
    for contexts in (64,80,128):
        lengths=[n-61+(i%62) for i in range(contexts)]
        rows=torch.tensor([r for length in lengths for r in range(length-3,length)])
        check('near32k_q3_contexts'+str(contexts),lengths,[3]*contexts,q0[rows].reshape(-1,8,512).cuda(),
            key,value,table[:contexts],exact[rows-(n-64)],True)
    lengths=[17,18,31,32,33,255,256,257];counts=[1,3,2,1,3,2,1,3]
    rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True) for r in range(length-count,length)])
    expected=fp64_reference(q0,k0,v0,rows,metadata)
    check('ragged_causal_boundaries',lengths,counts,q0[rows].reshape(-1,8,512).cuda(),
        key,value,table[:len(lengths)],expected,False)
    query=torch.full((3,8,512),-1.,dtype=torch.bfloat16,device='cuda')
    ones=torch.ones((2,16,1,512),dtype=torch.bfloat16,device='cuda')
    check('finite_negative_scores',[18],[3],query,ones,ones,
        torch.tensor([[0,1]],dtype=torch.int32,device='cuda'),torch.ones((3,4096),dtype=torch.float64),False)
    result=dict(passed=len(reports)==9 and all(r['passed'] for r in reports),cases=reports,
        operation='global_three_query_M32',GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],
        capture_manifest_sha256=sha(capture/'manifest.json'),tail_FP64_sha256=sha(output/'tail_FP64.safetensors'),
        sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors'),
        max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        scope='Operation-only original controlled-retrieval QAT post-norm/RoPE BF16 inputs, not an ADK actor capture. '
        'Native2D for global max_query3, versus same native kernel/FP32 reductions/masks/softmax with query tile32 '
        'and four warps selected only for max_query3/global512. Native q1/2/4/5 controls;64/80/128 physically disjoint '
        'near32K contexts, original tail positions/all valid KV; NaNs in unused page slots; ragged causal and finite '
        'negative-score controls. Same represented-input CPU FP64 and original fixed budget, before timing. '
        'Ten alternating warm/256MiB-evicted eager/graph calls. Bit equality diagnostic, no serving, quality or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.worker:
        worker(args.capture,args.reference,args.output)
    else:
        run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
