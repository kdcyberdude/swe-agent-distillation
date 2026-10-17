"""Exhaustive BF16/native and cold-speed gate for Mirage's softcap chain."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import uuid

from inference_mirage_probe import run_container,sha


_ACTIVE=None


def child(spec,output):
    import torch
    from vllm.config import VllmConfig,set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from inference_mirage_softcap import Softcap
    from inference_mirage_probe import timings
    from mirage_projection import errors
    global _ACTIVE
    @torch.library.custom_op('mirage_softcap_probe::apply',mutates_args=('last',),device_types='cuda')
    def candidate(x:torch.Tensor,last:torch.Tensor,reciprocal:int)->torch.Tensor:
        return _ACTIVE(x,last,reciprocal)
    @candidate.register_fake
    def fake(x,last,reciprocal):return torch.empty_like(x)
    rows=[]
    for device,arch in ((0,120),(2,89)):
        torch.cuda.set_device(device);prop=torch.cuda.get_device_properties(device)
        if prop.major*10+prop.minor!=arch or str(prop.uuid).removeprefix('GPU-')!=spec['gpu_uuids'][device].removeprefix('GPU-'):
            raise ValueError('Pinned GPU/architecture mismatch')
        with set_current_vllm_config(VllmConfig()):
            processor=LogitsProcessor(262144,logits_as_input=True,soft_cap=30.)
        native=lambda x:processor.forward(None,x)
        _ACTIVE=Softcap('/bundle',json.loads(Path('/bundle/completion.json').read_text()))
        # Every possible BF16 bit pattern, including signed zero/subnormals.
        x=torch.arange(65536,dtype=torch.int32).to(torch.int16).view(torch.bfloat16)[None,:].to(device)
        last=torch.empty_like(x);valid=~torch.isnan(x);finite=torch.isfinite(x)
        control=native(x);normalized=(x[finite].double()/30).to(torch.bfloat16).double()
        reference=torch.tanh(normalized).to(torch.bfloat16).double()*30
        bench=torch.linspace(-48,48,262144,device=device).to(torch.bfloat16)[None,:]
        bench_last=torch.empty_like(bench)
        for reciprocal in (0,1):
            value=candidate(x,last,reciprocal);torch.cuda.synchronize()
            row=dict(arch=arch,device=device,reciprocal=reciprocal,finite_input_patterns=int(finite.sum()),
                non_NaN_input_bit_mismatches=int((value.view(torch.int16)[valid]!=control.view(torch.int16)[valid]).sum()),
                NaN_masks_identical=bool(torch.equal(torch.isnan(value),torch.isnan(control))),
                snapshot_bits_exact=bool(torch.equal(last.view(torch.int16),x.view(torch.int16))),
                native_error=errors(control[finite],reference),candidate_error=errors(value[finite],reference))
            stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):fresh=candidate(-x,last,reciprocal)
            stream.synchronize();fresh_control=native(-x)
            row['fresh_stream_bit_mismatches']=int((fresh.view(torch.int16)[valid]!=fresh_control.view(torch.int16)[valid]).sum())
            static=x.clone();graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.Stream(device=device)):
                replay=candidate(static,last,reciprocal)
            before=_ACTIVE.hits(device);static.copy_(-x);graph.replay();torch.cuda.synchronize()
            row['replay_hits']=_ACTIVE.hits(device)-before
            row['replay_bit_mismatches']=int((replay.view(torch.int16)[valid]!=fresh_control.view(torch.int16)[valid]).sum())
            row['replay_snapshot_bits_exact']=bool(torch.equal(last.view(torch.int16),static.view(torch.int16)))
            row['passed']=(row['finite_input_patterns']==65280 and row['non_NaN_input_bit_mismatches']==0 and row['NaN_masks_identical'] and
                row['snapshot_bits_exact'] and row['fresh_stream_bit_mismatches']==0 and row['replay_hits']==1 and
                row['replay_bit_mismatches']==0 and row['replay_snapshot_bits_exact'] and all(row[k]['relative_l2']<=.01 and
                row[k]['max_error_over_reference_rms']<=.1 for k in ('native_error','candidate_error')))
            if row['passed']:
                run=lambda:candidate(bench,bench_last,reciprocal)
                row['native_cold_before_us']=timings(lambda:native(bench),True)
                row['mirage_cold_us']=timings(run,True);row['native_cold_after_us']=timings(lambda:native(bench),True)
                row['native_hot_us']=timings(lambda:native(bench),False);row['mirage_hot_us']=timings(run,False)
                row['cold_speedup']=min(statistics.median(row['native_cold_before_us']),statistics.median(row['native_cold_after_us']))/statistics.median(row['mirage_cold_us'])
            else:row['cold_speedup']=0.
            rows.append(row);(output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
            torch.save(dict(x=x.cpu(),native=control.cpu(),candidate=value.cpu(),reference=reference.cpu(),fresh=fresh.cpu(),replay=replay.cpu()),output/f'sm{arch}_reciprocal{reciprocal}.pt')
            print(json.dumps({k:row[k] for k in ('arch','reciprocal','passed','non_NaN_input_bit_mismatches','cold_speedup')}),flush=True)
    selected=[]
    for arch in (89,120):
        choices=[r for r in rows if r['arch']==arch and r['passed'] and r['cold_speedup']>=1.1]
        if choices:selected.append(max(choices,key=lambda r:r['cold_speedup']))
    (output/'completion.json').write_text(json.dumps(dict(completed=True,promoted=False,minimum_cold_speedup=1.1,rows=rows,selected=selected,
        native_source_sha256=hashlib.sha256(inspect.getsource(LogitsProcessor.forward).encode()).hexdigest(),
        scope='Actual native LogitsProcessor eager softcap for BF16 head output, original cap30/scale1. Every finite BF16 bit pattern plus infinities compared bitwise; NaN masks checked. Fused counter/full-first-row snapshot costs included. FP64/fresh stream/changed-input graph replay, before-after native cold controls. No whole-model speed or task-quality claim.'),indent=2)+'\n')


def parent(args,spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['gpu_uuids']:raise ValueError('Reserve all0–5/exclude6')
    if sha(Path(spec['bundle'])/'completion.json')!=spec['bundle_completion_sha256']:raise ValueError('CPU bundle changed')
    for name,digest in spec['frozen_sha256'].items():
        if sha(Path(spec['frozen'])/name)!=digest:raise ValueError('Frozen source changed')
    args.output.mkdir(parents=True,exist_ok=False);name='adk-softcap-'+uuid.uuid4().hex[:12]
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','4g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['gpu_uuids']),'-e','OMP_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1']
    for source,target,ro in [(spec['frozen'],'/probe',True),(spec['bundle'],'/bundle',True),(str(args.spec.resolve()),'/spec.json',True),(str(args.output.resolve()),'/out',False)]:
        command+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if ro else '')]
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=10s','340s','/usr/bin/python3',
        '/probe/inference_mirage_softcap_probe.py','--child','--spec','/spec.json','--output','/out']
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n');run_container(command,name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--child',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    if args.child:
        import torch
        with torch.inference_mode():child(spec,args.output)
    else:parent(args,spec)
