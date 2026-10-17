"""Actual-image screen of original BF16 heads/MTP with Mirage SIMT GEMV."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import uuid

from inference_mirage_probe import run_container


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child(spec,output):
    import torch
    from inference_mirage_probe import tensor,timings
    from inference_mirage_fp8_graph import load
    from mirage_projection import errors,fp64_reference
    torch.cuda.set_device(5);prop=torch.cuda.get_device_properties(5)
    if prop.major*10+prop.minor!=120 or str(prop.uuid).removeprefix('GPU-')!=spec['gpu_uuids'][5].removeprefix('GPU-'):
        raise ValueError('Require the pinned physical5090/GPU5')
    records=json.loads(Path('/kernels/manifest.json').read_text())['records'];rows=[]
    for family in ('31b_head_tp2','qwen_mtp_fc','qwen_head'):
        directory=Path('/models/large' if family=='31b_head_tp2' else '/models/qwen')
        original=tensor(directory,'mtp.fc.weight' if family=='qwen_mtp_fc' else 'lm_head.weight')
        if family=='31b_head_tp2':original=original[:131072].contiguous()
        weight=original.to('cuda:5')
        if weight.dtype!=torch.bfloat16:raise ValueError('Only original BF16 modules')
        torch.manual_seed(42);x=torch.randn(1,weight.shape[1],device=weight.device,dtype=weight.dtype)
        reference=fp64_reference(x,weight);native=lambda:x@weight.t();control=native()
        before,hot=timings(native,True),timings(native,False)
        fingerprint=hashlib.sha256(memoryview(original.view(torch.uint8).numpy())).hexdigest()
        torch.save(dict(x=x.cpu(),native=control.cpu(),reference=reference.cpu(),weight_sha256=fingerprint),output/(family+'_inputs.pt'))
        for record in [r for r in records if r['family']==family]:
            if (record['output_n'],record['k'])!=tuple(weight.shape):raise ValueError('Original module shape changed')
            kernel=load('/kernels',record);pn=record['partition_n']
            def candidate(a=x):
                result=torch.empty((1,weight.shape[0]),device=weight.device,dtype=weight.dtype)
                for start in range(0,weight.shape[0],pn):
                    kernel[(pn//record['tile_n'],1,1)](result[:,start:start+pn],a,weight[start:start+pn],
                        num_warps=record['num_warps'],num_stages=record['num_stages'])
                return result
            value=candidate();torch.cuda.synchronize()
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):fresh=candidate(-x.clone())
            stream.synchronize()
            static=x.clone();graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):replayed=candidate(static)
            static.copy_(-x);graph.replay();torch.cuda.synchronize()
            row=dict(record,weight_sha256=fingerprint,native_cold_before_us=before,native_hot_us=hot,
                native_BF16_mismatches=int((value!=control).sum()),native_error=errors(control,reference),
                candidate_error=errors(value,reference),fresh_stream_error=errors(fresh,-reference),graph_replay_error=errors(replayed,-reference))
            row['passed']=all(row[key]['relative_l2']<=.01 and row[key]['max_error_over_reference_rms']<=.1
                for key in ('native_error','candidate_error','fresh_stream_error','graph_replay_error'))
            if row['passed']:
                row['mirage_cold_us']=timings(candidate,True);row['mirage_hot_us']=timings(candidate,False)
            rows.append(row)
            torch.save(dict(candidate=value.cpu(),fresh=fresh.cpu(),replayed=replayed.cpu()),output/f'{family}_tn{record["tile_n"]}_outputs.pt')
        after=timings(native,True)
        for row in rows[-6:]:
            row['native_cold_after_us']=after
            row['cold_speedup']=min(statistics.median(before),statistics.median(after))/statistics.median(row['mirage_cold_us']) if row['passed'] else 0.
        (output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(dict(family=family,passed=sum(r['passed'] for r in rows[-6:]),best_cold_speedup=max(r['cold_speedup'] for r in rows[-6:]))),flush=True)
    selected=[]
    for family in ('31b_head_tp2','qwen_mtp_fc','qwen_head'):
        eligible=[r for r in rows if r['family']==family and r['passed'] and r['cold_speedup']>=1.1]
        if eligible:selected.append(max(eligible,key=lambda r:r['cold_speedup']))
    (output/'completion.json').write_text(json.dumps(dict(completed=True,promoted=False,minimum_cold_speedup=1.1,
        rows=rows,selected=selected,scope='Mirage B1 GEMV, original BF16 modules, changed FP32 reduction order. Full FP64/fresh-stream/graph checks and before-after cold native controls. Numerical/performance only; no model-quality or instrumented model-admission qualification.'),indent=2)+'\n')


def parent(args,spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['gpu_uuids']:raise ValueError('Reserve all0–5/exclude6')
    for key in ('kernel_manifest','cpu_semantics','offline_completion'):
        if sha(Path(spec[key]))!=spec[key+'_sha256'] or not json.loads(Path(spec[key]).read_text())['completed']:
            raise ValueError('Require the hashed CPU prerequisite: '+key)
    for name,digest in spec['frozen_sha256'].items():
        if sha(Path(spec['frozen'])/name)!=digest:raise ValueError('Frozen source changed')
    args.output.mkdir(parents=True,exist_ok=False);name='adk-mirage-gemv-'+uuid.uuid4().hex[:12]
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','4g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['gpu_uuids']),'-e','OMP_NUM_THREADS=1',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','TRITON_CACHE_DIR=/out/cache']
    for source,target,readonly in [(spec['frozen'],'/probe',True),(spec['kernel_directory'],'/kernels',True),
            (str(args.spec.resolve()),'/spec.json',True),(str(args.output.resolve()),'/out',False)]:
        command+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if readonly else '')]
    for label,path in spec['models'].items():command+=['--mount',f'type=bind,source={path},target=/models/{label},readonly']
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=10s','340s',
        '/usr/bin/python3','/probe/inference_mirage_bf16_gemv_probe.py','--child','--spec','/spec.json','--output','/out']
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n');run_container(command,name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--child',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text());child(spec,args.output) if args.child else parent(args,spec)
