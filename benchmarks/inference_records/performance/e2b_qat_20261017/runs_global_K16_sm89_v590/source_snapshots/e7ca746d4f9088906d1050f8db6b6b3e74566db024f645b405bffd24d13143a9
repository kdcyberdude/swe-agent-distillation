"""Compare production Triton3D decode with Triton2D on original BF16 Q/K/V."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

from inference_adk_qat_attention_probe import run, sha, validate_device_identity


def paged_inputs(q, k, v, rows):
    import torch
    page=16
    if k.shape!=v.shape or any(int(row)<0 or int(row)>=len(k) for row in rows):
        raise ValueError('Require original keys/values and valid query rows')
    padding=(-len(k))%page
    if padding:
        # Only unused physical slots in the final page are initialized. Actual
        # sequence lengths still mask these slots, with no padded queries/work.
        k=torch.cat([k,k.new_zeros((padding,*k.shape[1:]))])
        v=torch.cat([v,v.new_zeros((padding,*v.shape[1:]))])
    lengths=rows.to(torch.int32)+1
    counts=(lengths+page-1)//page
    ptr=torch.cat([torch.zeros(1,dtype=torch.int32),counts.cumsum(0).to(torch.int32)])
    table=torch.full((len(rows),int(counts.max())),-1,dtype=torch.int32)
    keys,values=[],[]
    for i,count in enumerate(counts.tolist()):
        table[i,:count]=torch.arange(int(ptr[i]),int(ptr[i+1]),dtype=torch.int32)
        # Physically separate pages per context avoid artificial cross-request
        # cache sharing in this repeated-prefix operation diagnostic.
        keys.append(k[:count*page].reshape(count,page,*k.shape[1:]).clone())
        values.append(v[:count*page].reshape(count,page,*v.shape[1:]).clone())
    return q[rows].contiguous(),torch.cat(keys),torch.cat(values),table,lengths,ptr,(lengths-1)%page+1


def native_call(q,k,v,table,lengths,metadata,*,segments=0):
    import torch
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    cu=torch.arange(len(q)+1,dtype=torch.int32,device=q.device)
    output=torch.empty_like(q)
    maximum=int(lengths.max())
    scratch={}
    if segments:
        # The original ModelConfig reports8Q/1KV and head_size512 for both
        # layer types. Production uses threshold128 and16 FP32 segments.
        if len(q)>128 or segments!=16 or q.shape[1]!=8 or q.shape[2] not in (256,512):
            raise ValueError('Require the original production decode layout')
        scratch=dict(seq_threshold_3D=128,num_par_softmax_segments=16,
            softmax_segm_output=torch.empty((128,8,16,512),dtype=torch.float32,device=q.device),
            softmax_segm_max=torch.empty((128,8,16),dtype=torch.float32,device=q.device),
            softmax_segm_expsum=torch.empty((128,8,16),dtype=torch.float32,device=q.device))
    def call():
        unified_attention(q=q,k=k,v=v,out=output,cu_seqlens_q=cu,max_seqlen_q=1,
            seqused_k=lengths,max_seqlen_k=maximum,softmax_scale=metadata['scale'],causal=True,
            window_size=tuple(metadata['sliding_window']),block_table=table,
            softcap=metadata['logits_soft_cap'],q_descale=None,k_descale=None,v_descale=None,**scratch)
        return output
    return call


def graph_call(call):
    import torch
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):output=call()
    torch.cuda.current_stream().wait_stream(stream)
    def replay():
        graph.replay()
        return output
    return replay


def timings(calls,flush):
    import torch
    result={name:dict(warm=[],evicted_256MiB=[]) for name in calls}
    for state in ('warm','evicted_256MiB'):
        for repeat in range(10):
            for name in (list(calls) if repeat%2==0 else list(reversed(calls))):
                if state=='evicted_256MiB':flush.fill_(repeat)
                torch.cuda.synchronize()
                start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                before=time.monotonic_ns();start.record();value=calls[name]();stop.record()
                torch.cuda.synchronize()
                result[name][state].append(dict(GPU_ms=start.elapsed_time(stop),wall_ms=(time.monotonic_ns()-before)/1e6))
    return result


def worker(capture,reference,output):
    import torch
    from safetensors.torch import load_file,save_file
    from inference_adk_qat_projection_probe import scored_error
    from inference_adk_qat_numeric import error_metrics
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.startswith('GPU-') or ',' in visible:raise ValueError('Require one admitted GPU UUID')
    prop=torch.cuda.get_device_properties(0);validate_device_identity(prop,visible)
    manifest=json.loads((capture/'manifest.json').read_text());control=json.loads((reference/'audit.json').read_text())
    if (not control['passed'] or sha(capture/'manifest.json')!=control['original_capture_manifest_sha256'] or
            sha(capture/'projection_inputs.safetensors')!=control['original_capture_tensor_sha256'] or
            sha(reference/'attention_FP64.safetensors')!=control['FP64_file_sha256']):
        raise ValueError('Original represented inputs or FP64 control changed')
    output.mkdir(exist_ok=False)
    (output/'device_identity.json').write_text(json.dumps(dict(expected_UUID=visible,actual_UUID_string=str(prop.uuid),name=prop.name,capability=[prop.major,prop.minor]),indent=2)+'\n')
    inputs=load_file(capture/'projection_inputs.safetensors');exact=load_file(reference/'attention_FP64.safetensors')
    flush=torch.empty(256*1024**2,dtype=torch.uint8,device='cuda');reports=[]
    for name,meta in manifest['attention'].items():
        rows=exact[name+'.rows'].repeat(2);fp64=exact[name+'.FP64'].repeat(2,1)
        tokens=inputs[name+'.k'].shape[0]
        full=[inputs[name+'.'+part].reshape(tokens,heads,meta['head_size'])
              for part,heads in (('q',meta['num_heads']),('k',meta['num_kv_heads']),('v',meta['num_kv_heads']))]
        q,k,v,table,lengths,ptr,last=[x.cuda() for x in paged_inputs(*full,rows)]
        eager=dict(native=native_call(q,k,v,table,lengths,meta,segments=16),
            native_2d=native_call(q,k,v,table,lengths,meta))
        modes=dict(eager=eager,cuda_graph={backend:graph_call(call) for backend,call in eager.items()})
        errors,selected,measured={},{},{}
        for mode,calls in modes.items():
            samples={backend:call().reshape(128,-1).cpu() for backend,call in calls.items()}
            errors[mode]={backend:scored_error(fp64,value,rows) for backend,value in samples.items()}
            errors[mode]['candidate_to_native']=error_metrics(samples['native'].double(),samples['native_2d'])
            selected.update({mode+'.'+backend:value for backend,value in samples.items()})
            measured[mode]=timings(calls,flush)
        save_file(selected,output/(name+'.safetensors'))
        passed=all(errors[mode][backend]['passed'] for mode in errors for backend in ('native','native_2d'))
        passed &= all(errors[mode]['candidate_to_native']['normalized_RMS_error']<=.015625 for mode in errors)
        row=dict(name=name,batch=128,unique_original_rows=64,physically_disjoint_KV_pages=True,
            min_context=int(lengths.min()),max_context=int(lengths.max()),metadata=meta,passed=bool(passed),errors=errors,timings=measured,
            medians={mode:{backend:{state:statistics.median(r['GPU_ms'] for r in records) for state,records in states.items()} for backend,states in values.items()} for mode,values in measured.items()})
        reports.append(row)
        with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        del modes,eager,q,k,v,table,lengths,ptr,last
    result=dict(passed=len(reports)==2 and all(r['passed'] for r in reports),operation='decode',batch=128,cases=reports,
        GPU_UUID=visible,GPU_name=prop.name,capability=[prop.major,prop.minor],max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        scope='Forward decode operation only: original64 Q/K/V prefix rows duplicated into128 independent contexts with physically disjoint cache pages and original valid context lengths. Unused tail-page slots are masked; no padded queries or useful work. 8Q/1KV, original scales/masks and BF16. Production Triton3D threshold128/16 FP32 segments/padded head512 versus unchanged Triton2D. Eager and CUDA-graph replay. Scratch allocation excluded from operation timings, matching native persistent metadata allocation. No whole-model, task quality or MFU qualification.')
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise RuntimeError('Prospective native/candidate decode FP64 gate failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output)
    else:run(json.loads(args.spec.read_text()),args.output,decode=True)
