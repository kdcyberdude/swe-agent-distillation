"""Actual captured31B prefixes in separate native paired-decode KV pages."""
import argparse
import json
import os
from pathlib import Path
import statistics
from types import FunctionType

from inference_adk_qat_attention_probe import sha,validate_device_identity
from inference_31b_attention_operation import reference_selected,serving_pages
from inference_31b_value_columns_pairs import build
import inference_31b_value_columns_operation as launch

CASES=(((18,33),(5,5)),((33,257),(5,5)),((8193,31489),(5,5)),
    ((31489,8193),(5,5)),((31489,31489),(5,5)),
    ((33,31489),(5,3)),((31489,33),(3,5)),((31489,31489),(1,1)))


def pages(key,value,lengths):
    import torch
    if key.shape!=value.shape or key.shape[1:]!=(2048,) or len(lengths)!=2 or any(not 0<n<=len(key) for n in lengths):
        raise ValueError('Require two valid original BF16 prefix lengths')
    keys=[];values=[];blocks=[]
    for length in lengths:
        padding=(-length)%32
        keys.append(torch.cat((key[:length],key.new_full((padding,2048),float('nan')))))
        values.append(torch.cat((value[:length],value.new_full((padding,2048),float('nan')))))
        blocks.append((length+31)//32)
    guard=sum(blocks)
    keys.append(key.new_full((32,2048),float('nan')));values.append(value.new_full((32,2048),float('nan')))
    k,v=serving_pages(torch.cat(keys),torch.cat(values))
    table=torch.full((2,max(blocks)),guard,dtype=torch.int32)
    offset=0
    for i,count in enumerate(blocks):
        table[i,:count]=torch.arange(offset,offset+count,dtype=torch.int32);offset+=count
    return k,v,table


def worker(capture,reference,output,parts):
    import torch
    from safetensors.torch import load_file,save_file
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_decode_probe import graph_call,timings
    assert parts==4
    visible=os.environ['CUDA_VISIBLE_DEVICES'];prop=torch.cuda.get_device_properties(0)
    validate_device_identity(prop,visible)
    manifest=json.loads((capture/'manifest.json').read_text());items=[r for r in manifest['captures'] if r['capture']]
    assert manifest['completed'] and manifest['eager'] and not manifest['MTP'] and len(items)==1
    info=items[0];path=capture/'capture/global_attention.safetensors';assert sha(path)==info['tensor_sha256']
    inputs=load_file(path);meta=info['metadata'];mapping={r:i for i,r in enumerate(info['rows'])}
    assert (meta['num_heads'],meta['num_kv_heads'],meta['head_size'],meta['sliding_window'])==(32,4,512,[-1,-1])
    candidate=build(unified_attention,parts);router=candidate.value_columns_router
    output.mkdir(exist_ok=False);saved={};reports=[]
    flush=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda')
    for lengths,counts in CASES:
        selected=[list(range(length-count,length)) for length,count in zip(lengths,counts,strict=True)]
        queries=[inputs['q'][[mapping[p] for p in rows]] for rows in selected]
        exact=torch.cat([reference_selected(q,inputs['k'][:length],inputs['v'][:length],pos,meta)
            for q,length,pos in zip(queries,lengths,selected,strict=True)])
        q=torch.cat(queries).reshape(sum(counts),32,512).cuda()
        k,v,table=pages(inputs['k'],inputs['v'],lengths)
        # Recreate the physical interleaved allocation on GPU rather than
        # copying each noncontiguous K/V view into separate contiguous tensors.
        packed=torch.empty((len(k),4,32,1024),dtype=k.dtype,device='cuda')
        key,value=packed.transpose(1,2).split(512,dim=-1)
        key.copy_(k);value.copy_(v);table=table.cuda()
        cu=torch.tensor([0,counts[0],sum(counts)],dtype=torch.int32,device='cuda')
        sequence_lengths=torch.tensor(lengths,dtype=torch.int32,device='cuda')
        scales=torch.ones((),dtype=torch.float32,device='cuda').expand(2,4)
        scratch=dict(seq_threshold_3D=128,num_par_softmax_segments=16,
            softmax_segm_output=torch.empty(sum(counts),32,16,512,device='cuda'),
            softmax_segm_max=torch.empty(sum(counts),32,16,device='cuda'),
            softmax_segm_expsum=torch.empty(sum(counts),32,16,device='cuda'))
        calls={};buffers={};before=router.selected
        for name,function in (('native',unified_attention),('columns4',candidate)):
            buffer=torch.full((sum(counts)+2,32,512),float('nan'),dtype=q.dtype,device='cuda')
            result=buffer[1:-1];buffers[name]=buffer
            def call(function=function,result=result):
                function(q=q,k=key,v=value,out=result,cu_seqlens_q=cu,max_seqlen_q=max(counts),
                    seqused_k=sequence_lengths,max_seqlen_k=max(lengths),softmax_scale=meta['scale'],causal=True,
                    window_size=(-1,-1),block_table=table,softcap=meta['logits_soft_cap'],
                    q_descale=None,k_descale=scales,v_descale=scales,
                    kv_quant_mode=unified_attention.__globals__['KVQuantMode'].NONE,**scratch)
                return result
            calls[name]=call
        modes=dict(eager=calls,cuda_graph={n:graph_call(f) for n,f in calls.items()})
        label='P'+'_'.join(map(str,lengths))+'_q'+'_'.join(map(str,counts))
        errors={};identical={}
        for mode,functions in modes.items():
            values={n:f().reshape(sum(counts),-1).cpu() for n,f in functions.items()}
            errors[mode]={n:metrics(exact,x) for n,x in values.items()}
            identical[mode]=torch.equal(values['native'],values['columns4'])
            for name,tensor in values.items():saved[label+'.'+mode+'.'+name]=tensor
        bounds=all(torch.isnan(buffer[[0,-1]]).all() for buffer in buffers.values())
        selected_route=router.selected>before
        assert selected_route==(counts==(5,5))
        passed=bool(bounds and all(identical.values()) and all(e['passed'] for m in errors.values() for e in m.values()))
        measured={mode:timings(functions,flush) for mode,functions in modes.items()} if passed and counts==(5,5) else {}
        medians={mode:{name:{state:statistics.median(x['GPU_ms'] for x in samples)
            for state,samples in states.items()} for name,states in backends.items()} for mode,backends in measured.items()}
        row=dict(label=label,lengths=lengths,counts=counts,passed=passed,errors=errors,
            native_candidate_bytes_equal=identical,output_bounds_intact=bool(bounds),selected=selected_route,
            timings=measured,median_GPU_ms=medians,KV_strides=list(key.stride()))
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        save_file(saved,output/'sampled_outputs.safetensors')
        if not passed:raise RuntimeError('Paired native byte/FP64/output-bound gate failed')
    result=dict(passed=len(reports)==len(CASES) and all(r['passed'] for r in reports),cases=reports,
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],value_parts=parts,
        capture_tensor_sha256=sha(path),sampled_outputs_sha256=sha(output/'sampled_outputs.safetensors'),
        router=dict(selected=router.selected,kernel_fallback=router.fallback,host_fallback=candidate.native_fallback_calls,
            compiled_kernels=list(router.compiled.values())),
        scope='Two physically separate page-aligned retained real31B BF16 prefixes, original FP64 and ALL native byte checks. Native2D QK/KV loop/softmax untouched; only independent V/output columns partitioned. Mixed contexts and partial-query/q1fallback, NaN unused/guard pages, output guards and actual interleaved KV/scales. Operation only; no model-quality or MFU claim.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')


def run(spec,output):
    function=FunctionType(launch.run.__code__,launch.run.__globals__|dict(__file__=__file__),
        launch.run.__name__,launch.run.__defaults__,launch.run.__closure__)
    return function(spec,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--parts',type=int,choices=(4,));parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output,args.parts)
    else:run(json.loads(args.spec.read_text()),args.output)
