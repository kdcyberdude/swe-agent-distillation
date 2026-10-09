"""Default-off one retained SM120 dense softmax API row-scheduling screen."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREP=HERE/'e2b_softmax_resource_preparation_v1.json'
ADMITTED=HERE/'e2b_softmax_resource_admitted_plan_v2.json'
UUID='GPU-1738707b-dfa6-96df-839a-a291d4272011'


def require(value,message):
    if not value:raise ValueError(message)


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def pinned(value):
    require(set(value)=={'path','sha256'} and sha(value['path'])==value['sha256'],'Immutable artifact changed');return Path(value['path'])


def library(value,name):
    path=pinned(value);spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def summary(blocks):
    result={}
    for metric in ('CUDA_event_ms_per_call','synchronized_wall_ms_per_call'):
        native=[b[metric] for b in blocks if b['arm']=='native'];candidate=[b[metric] for b in blocks if b['arm']=='candidate']
        result[metric]=dict(native_median=statistics.median(native),candidate_median=statistics.median(candidate),native_over_candidate=statistics.median(native)/statistics.median(candidate))
    return result


def owners():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
    return [int(line.split(',')[1].strip()) for line in result.stdout.splitlines() if line.split(',')[0].strip()==UUID]


def execute(plan,output):
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned source changed: '+path)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and len(os.sched_getaffinity(0))==1,'Exact GPU5/one queued CPU required')
    require(not owners(),'GPU5 has another compute owner; pure graphics is allowed')
    import torch
    from safetensors.torch import load_file,save_file
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    native=library(plan['native_library'],'e2b_softmax_backward')
    candidate=library(plan['candidate_library'],'e2b_softmax_resource_head_interleave_resume_20261008')
    compile_receipt=read(pinned(plan['compile_receipt']))
    require(compile_receipt['status']=='CPU_SM120_COMPILE_COMPLETED' and compile_receipt['compiled_library']==plan['candidate_library']
        and compile_receipt['CUDA_arch_list']=='12.0' and compile_receipt['CUDA_context_initialized'] is False,'CPU compiled candidate binding differs')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    properties=torch.cuda.get_device_properties(0)
    require(torch.cuda.get_device_capability()==(12,0) and str(properties.uuid).removeprefix('GPU-')==UUID.removeprefix('GPU-'),'Actual SM120 UUID differs')
    fixture=pinned(plan['fixture']);meta=read(pinned(plan['fixture_metadata']));cpu=load_file(str(fixture))
    T=7436;H=8;D=256
    require(meta['kind']=='local' and meta['layer']==0 and meta['groups']==8 and meta['sliding_window']==512 and meta['scaling']==1.0 and meta['dropout']==0.0 and meta['softcap'] is None,'Original five-argument attention metadata differs')
    require(cpu['query'].shape==(1,H,T,D) and cpu['key'].shape==cpu['value'].shape==(1,1,T,D)
        and cpu['mask'].shape==(1,1,T,T) and cpu['upstream_gradient'].shape==(1,T,H,D)
        and all(v.dtype==torch.bfloat16 and bool(torch.isfinite(v).all()) for v in cpu.values()),'Retained BF16 shape/finite input contract differs')
    tensors={}
    for name in ('query','key','value'):
        tensors[name]=torch.empty_strided(cpu[name].shape,meta['strides'][name],device='cuda',dtype=torch.bfloat16);tensors[name].copy_(cpu[name])
    require(tensors['query'].stride()==tuple(meta['strides']['query']),'Original interleaved query stride differs')
    mask=cpu['mask'].to('cuda');require(mask.stride()==(T*T,T*T,T,1),'Original shared-head BF16 mask stride differs')
    # Same retained BF16 operands; native GEMMs happen once and are outside all timed APIs.
    query=tensors['query'];key=tensors['key'].expand(1,H,T,D);value=tensors['value'].expand(1,H,T,D)
    scores=torch.matmul(query,key.transpose(-1,-2)).contiguous()
    upstream=cpu['upstream_gradient'].to('cuda').transpose(1,2)
    dP=torch.matmul(upstream,value.transpose(-1,-2)).contiguous()
    del tensors,query,key,value,upstream,cpu
    rows=plan['selected_rows'];index=torch.tensor(rows,device='cuda');selected_mask=mask[0,0,index]
    masked=(scores[0,:,index]+selected_mask).float();reference_P=torch.softmax(masked,dim=-1)
    reference_FW=reference_P.to(torch.bfloat16)
    reference_BW=torch.ops.aten._softmax_backward_data(dP[0,:,index].float(),reference_P,-1,torch.float32).to(torch.bfloat16)
    proof=dict(scores=scores[0,:,index].cpu().contiguous(),mask=selected_mask.cpu().contiguous(),dP=dP[0,:,index].cpu().contiguous(),expected_FW=reference_FW.cpu().contiguous(),expected_BW=reference_BW.cpu().contiguous())
    del reference_P,masked
    numerical={};operations={'FW':lambda module:module.forward_recompute(scores,mask),'BW':lambda module:module.backward_recompute(scores,mask,dP)}
    for operation,fn in operations.items():
        a=fn(native);b=fn(candidate);torch.cuda.synchronize()
        unequal=int((a.view(torch.int16)!=b.view(torch.int16)).sum());finite_a=bool(torch.isfinite(a).all());finite_b=bool(torch.isfinite(b).all())
        expected=reference_FW if operation=='FW' else reference_BW
        selected_native=a[0,:,index];selected_candidate=b[0,:,index]
        numerical[operation]=dict(full_elements=a.numel(),full_BF16_bytes_exact=unequal==0,mismatched_raw_BF16_elements=unequal,native_finite=finite_a,candidate_finite=finite_b,
            selected_native_equals_expected_bytes=torch.equal(selected_native.view(torch.int16),expected.view(torch.int16)),selected_candidate_equals_expected_bytes=torch.equal(selected_candidate.view(torch.int16),expected.view(torch.int16)),selected_rows=rows)
        proof['native_'+operation]=selected_native.cpu().contiguous();proof['candidate_'+operation]=selected_candidate.cpu().contiguous()
        del a,b,selected_native,selected_candidate
    del reference_FW,reference_BW
    proof_path=output/'selected-rows.safetensors';save_file(proof,str(proof_path));del proof
    eligible=all(v['full_BF16_bytes_exact'] and v['native_finite'] and v['candidate_finite'] and v['selected_native_equals_expected_bytes'] and v['selected_candidate_equals_expected_bytes'] for v in numerical.values())
    timing={}
    if eligible:
        for operation,fn in operations.items():
            for module in (native,candidate):
                for _ in range(2):out=fn(module);del out
            torch.cuda.synchronize();blocks=[];stop=False
            for cycle in range(3):
                for arm in ('native','candidate','candidate','native'):
                    module=native if arm=='native' else candidate;torch.cuda.synchronize();start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    began=time.monotonic();start.record()
                    for _ in range(16):out=fn(module);del out
                    end.record();end.synchronize();wall=time.monotonic()-began
                    blocks.append(dict(cycle=cycle,arm=arm,calls=16,CUDA_event_ms_per_call=start.elapsed_time(end)/16,synchronized_wall_ms_per_call=wall*1000/16))
                first=summary(blocks[-4:])
                if cycle==0 and all(v['candidate_median']>1.20*v['native_median'] for v in first.values()):stop=True;break
            timing[operation]=dict(blocks=blocks,summary=summary(blocks),early_stop_more_than20pct_slower=stop)
    torch.cuda.synchronize();end_owners=owners();require(set(end_owners)=={os.getpid()},'Unexpected GPU5 compute owner during operation screen')
    resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(),peak_reserved_GPU_bytes=torch.cuda.max_memory_reserved(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        visible_UUID=UUID,GPU_capability=list(torch.cuda.get_device_capability()),current_compute_owners=end_owners,math_flags=dict(allow_tf32=torch.backends.cuda.matmul.allow_tf32,allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
    require(resources['peak_allocated_GPU_bytes']<=7.5*2**30 and resources['peak_reserved_GPU_bytes']<=8*2**30 and resources['peak_RSS_bytes']<=8*2**30,'Exact allocator/card/host caps exceeded')
    return dict(schema='e2b_softmax_resource_operation_v1',status='EXACT_ROW_SCHEDULING_SCREEN_COMPLETED' if eligible else 'NUMERICAL_SCREEN_FAILED_TIMING_SKIPPED',plan_sha256=sha(ADMITTED),source_sha256=plan['source_sha256'],native_library=plan['native_library'],candidate_library=plan['candidate_library'],compile_receipt=plan['compile_receipt'],fixture=plan['fixture'],fixture_metadata=plan['fixture_metadata'],
        tokens=T,heads=H,model_metadata=meta,represented_operand_derivation='Same retained actual BF16 Q/K/V/upstream, original strides; full native QK and dP GEMMs once outside timing, TF32/reducedBF16/reducedFP16False. No fresh model/training or synthetic wide case.',
        native_vs_candidate_numerical=numerical,eligible_for_operation_timing=eligible,proof=dict(path=str(proof_path),sha256=sha(proof_path)),timing=timing,resources=resources,
        scope='One retained historical SM120 local7436 primitive input case, pure block row permutation, diagnostic shared-host complete softmax APIs. No fullSFT/DDP/quality/DRAM/PCIe or physical-limit qualification.',training_qualified=False,quality_qualified=False,performance_qualified=False,automatic_promotion=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"fixture_reads":0}');return
    began=time.monotonic()
    def alarm(signum,frame):raise TimeoutError('Original90s diagnostic bound exceeded')
    signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,90)
    require(args.plan.resolve()==ADMITTED and not args.output.exists(),'Exact admitted plan and append-only output required')
    plan=read(args.plan);prepared=read(PREP)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and set(plan)-set(prepared)=={'root_source_admission'},'Exact root dispatch admission required')
    for key,value in prepared.items():
        if key not in ('dispatch_admitted','default_off','source_sha256','candidate_library','compile_receipt','fixture'):require(plan[key]==value,'Protected operation plan changed: '+key)
    require(all(plan['source_sha256'].get(k)==v for k,v in prepared['source_sha256'].items()),'Frozen source closure required')
    require(plan['fixture']['path']==prepared['fixture']['path'] and len(plan['fixture']['sha256'])==64,'Only retained fixture digest may be completed by root')
    require(plan['candidate_library'] is not None and plan['compile_receipt'] is not None,'Root compiled library and CPU receipt required')
    pinned(plan['root_source_admission']);args.output.mkdir()
    result=execute(plan,args.output);result['wall_seconds']=time.monotonic()-began
    require(result['wall_seconds']<=90,'Original operation time cap exceeded')
    with (args.output/'operation.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],wall_seconds=result['wall_seconds'],resources=result['resources'])))


if __name__=='__main__':main()
