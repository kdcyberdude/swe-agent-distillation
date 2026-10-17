"""Bounded actual-image GPU qualification of standalone Mirage projections."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import uuid


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def run_container(command,name):
    def terminated(signum,frame):
        raise SystemExit(128+signum)
    previous=signal.signal(signal.SIGTERM,terminated)
    try:
        subprocess.run(command,check=True,timeout=360)
    finally:
        subprocess.run(['docker','rm','-f',name],check=False,timeout=30,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM,previous)


def tensor(directory,name):
    from safetensors import safe_open
    for path in sorted(directory.glob('*.safetensors')):
        with safe_open(path,framework='pt',device='cpu') as values:
            if name in values.keys():
                return values.get_tensor(name)
    raise ValueError('Missing original checkpoint tensor: '+name)


def weights(family):
    import torch
    if family=='31b_head_tp2':
        return tensor(Path('/models/large'),'lm_head.weight')[:131072].contiguous()
    if family=='qwen_mtp_fc':
        return tensor(Path('/models/qwen'),'mtp.fc.weight')
    layer=0 if family=='e2b_mlp_12288' else 15
    prefix=f'model.language_model.layers.{layer}.mlp.'
    if family=='e2b_mlp_down':
        return tensor(Path('/models/small'),prefix+'down_proj.weight')
    return torch.cat([tensor(Path('/models/small'),prefix+part+'.weight') for part in ('gate_proj','up_proj')])


def timings(function,cold):
    import torch
    for _ in range(5):
        function()
    graph=torch.cuda.CUDAGraph()
    operations=1 if cold else 100
    with torch.cuda.graph(graph,stream=torch.cuda.Stream(device=torch.cuda.current_device())):
        retained=[function() for _ in range(operations)]
    flush=torch.ones(64*1024*1024,device='cuda') if cold else None
    result=[]
    for _ in range(20 if cold else 5):
        if flush is not None:
            flush.add_(1)
        before,after=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        before.record()
        graph.replay()
        after.record()
        after.synchronize()
        result.append(before.elapsed_time(after)*1000/operations)
    del retained
    return result


def child(spec,output):
    import torch
    from inference_mirage_cuda import Projection
    from mirage_projection import errors,fp64_reference
    torch.cuda.set_device(5)
    prop=torch.cuda.get_device_properties(5)
    if (prop.major,prop.minor)!=(12,0) or str(prop.uuid).removeprefix('GPU-')!=spec['gpu_uuids'][5].removeprefix('GPU-'):
        raise ValueError('Operation probe must use the pinned physical5090/GPU5')
    rows=[]
    source_rows=json.loads(Path('/bundle/libraries.json').read_text())
    for family in ('e2b_mlp_12288','e2b_mlp_24576','e2b_mlp_down','31b_head_tp2','qwen_mtp_fc'):
        original=weights(family)
        weight=original.to('cuda:5')
        if weight.dtype!=torch.bfloat16:
            raise ValueError('Probe only the unchanged BF16 modules')
        torch.manual_seed(42)
        x=torch.randn(1,weight.shape[1],dtype=weight.dtype,device=weight.device)
        last=torch.empty_like(x)
        reference=fp64_reference(x,weight)
        native=x@weight.t()
        fingerprint=hashlib.sha256(memoryview(original.view(torch.uint8).numpy())).hexdigest()
        safe_family=family.replace(':','_')
        torch.save(dict(x=x.cpu(),native=native.cpu(),reference=reference.cpu(),weight_sha256=fingerprint),
                   output/(safe_family+'_inputs.pt'))
        native_hot=timings(lambda:x@weight.t(),False)
        native_cold=timings(lambda:x@weight.t(),True)
        applicable=[r for r in source_rows if r['output_n']==weight.shape[0] and r['k']==weight.shape[1]]
        for index,record in enumerate(applicable):
            projection=Projection('/bundle',record)
            candidate=projection(x,weight,last)
            torch.cuda.synchronize()
            if not torch.equal(last,x):
                raise ValueError('Fused real-input snapshot did not capture the actual input')
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fresh=-x.clone()
                alternate=projection(fresh,weight,last)
            stream.synchronize()
            fresh_error=errors(alternate,-reference)
            static=x.clone()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replayed=projection(static,weight,last)
            before=projection.hits(weight.device)
            static.copy_(-x)
            graph.replay()
            torch.cuda.synchronize()
            after=projection.hits(weight.device)
            expected_hits=weight.shape[0]//record['partition_n']
            if after-before!=expected_hits or not torch.equal(last,-x):
                raise ValueError('Device counters/snapshots must observe graph replay and fresh input')
            row=record | dict(weight_sha256=fingerprint,directory='/bundle',
                native_error=errors(native,reference),candidate_error=errors(candidate,reference),
                fresh_stream_error=fresh_error,graph_replay_error=errors(replayed,-reference),
                graph_replay_hits=after-before,expected_graph_replay_hits=expected_hits,
                native_hot_us=native_hot,native_cold_us=native_cold)
            row['numerical_passed']=all(row[key]['relative_l2']<=.01 and row[key]['max_error_over_reference_rms']<=.1
                for key in ('native_error','candidate_error','fresh_stream_error','graph_replay_error'))
            torch.save(dict(candidate=candidate.cpu(),fresh_stream=alternate.cpu(),replayed=replayed.cpu()),
                       output/f'{safe_family}_{index}_outputs.pt')
            if row['numerical_passed']:
                row['mirage_hot_us']=timings(lambda:projection(x,weight,last),False)
                row['mirage_cold_us']=timings(lambda:projection(x,weight,last),True)
                row['cold_speedup']=statistics.median(native_cold)/statistics.median(row['mirage_cold_us'])
            else:
                row['cold_speedup']=0.
            rows.append(row)
            (output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps(dict(family=family,library=record['library'],numerical=row['numerical_passed'],
                                  speedup=row['cold_speedup'])),flush=True)
        del weight,original,reference,native,x,last
        torch.cuda.empty_cache()
    selected=[]
    for row in rows:
        if not row['numerical_passed'] or row['cold_speedup']<1.1:
            continue
        key=(row['family'],row['k'],row['output_n'],row['target'])
        previous=next((r for r in selected if (r['family'],r['k'],r['output_n'],r['target'])==key),None)
        if previous is None:
            selected.append(row)
        elif row['cold_speedup']>previous['cold_speedup']:
            selected[selected.index(previous)]=row
    (output/'completion.json').write_text(json.dumps(dict(completed=True,minimum_cold_speedup=1.1,
        selected=selected,rows=rows,promoted=False,scope='Original BF16 module weights, synthetic represented inputs and same-input FP64, fresh stream, actual graph replay and cold/hot operation checks in the serving image. No whole-model speed or quality qualification.'),indent=2)+'\n')


def parent(args,spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['gpu_uuids']:
        raise ValueError('Reserve all physical GPUs0–5 and exclude6')
    bundle=Path(spec['bundle'])
    completion=bundle/'completion.json'
    if sha(completion)!=spec['bundle_completion_sha256'] or not json.loads(completion.read_text())['completed']:
        raise ValueError('Require the completed, hashed CPU build')
    if json.loads((bundle/'libraries.json').read_text())!=json.loads(completion.read_text())['libraries']:
        raise ValueError('Library manifest differs from the hashed build')
    for name,digest in spec['sources_sha256'].items():
        if sha(Path(spec['frozen'])/name)!=digest:
            raise ValueError('Frozen probe source changed')
    args.output.mkdir(parents=True,exist_ok=False)
    name='adk-mirage-probe-'+uuid.uuid4().hex[:12]
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','4g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['gpu_uuids']),
        '-e','OMP_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1',
        '--mount',f'type=bind,source={bundle},target=/bundle,readonly',
        '--mount',f'type=bind,source={spec["frozen"]},target=/probe,readonly',
        '--mount',f'type=bind,source={args.output.resolve()},target=/out',
        '--mount',f'type=bind,source={args.spec.resolve()},target=/spec.json,readonly']
    for label,path in spec['models'].items():
        command+=['--mount',f'type=bind,source={path},target=/models/{label},readonly']
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],
              '--signal=TERM','--kill-after=10s','340s','/usr/bin/python3','/probe/inference_mirage_probe.py',
              '--child','--spec','/spec.json','--output','/out']
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n')
    run_container(command,name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--child',action='store_true')
    args=parser.parse_args()
    spec=json.loads(args.spec.read_text())
    if args.child:
        child(spec,args.output)
    else:
        parent(args,spec)
