"""Closed E2B900 evidence joins using the existing strict byte/energy readout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from sft_large_comparison import readout as shared
from sft_large_comparison.common import write,sha


def power_reader(worker,uuids):
    telemetry=list(csv.DictReader((worker/'telemetry.csv').open()))
    helper=shared.counter_helpers()
    def power(low,high):
        return [dict(mean_power_watts=helper['energy_delta']([r for r in telemetry if r['uuid']==uuid],low,high)['energy_joules']/(high-low)) for uuid in uuids]
    return power


def native(job,plan):
    from safetensors import safe_open
    import torch
    worker=job/'worker'
    controller=json.loads((worker/'controller.json').read_text())
    shared.require(controller['passed'] and controller['closed'] and controller['collector_exit_codes']==[0]*6,
                   'Native runtime and strict collector close must succeed')
    actual=json.loads((worker/'result.json').read_text())
    shared.require(actual['inputs_sha256']==sha(plan['dataset_path']) and actual['lora_rank']==32,
                   'Actual native dataset and rank32 must match')
    clock=json.loads((worker/'measurement-clock.json').read_text())
    shared.require(clock['end']-clock['start']==900,'Native exact900 clock')
    events=[];all_steps=[];final_digests=[];total_flops=0
    for rank in range(6):
        report=next(r for r in actual['per_rank'] if r['rank']==rank)
        rows=report['rows']
        shared.require(rows==json.loads((worker/f'rank{rank}.json').read_text())['rows'],'Final/progress native row join')
        intervals=[json.loads(line) for line in (worker/f'rank{rank}.intervals.jsonl').read_text().splitlines()]
        flops=report['arithmetic']['useful_model_training_flops_estimate'];total_flops+=flops
        shared.require(report['initial_adapter_sha256']==shared.INITIAL_SHA and len(intervals)==len(rows)
            and [r['optimizer_step'] for r in rows[1:]]==list(range(1,len(rows))),
            'Native common initialization and continuous real Adam steps')
        digest=hashlib.sha256()
        with safe_open(worker/f'rank{rank}.training-state.safetensors',framework='pt') as reader:
            for index in range(len(report['parameter_names'])):
                digest.update(reader.get_tensor(f'parameter_{index}').contiguous().view(torch.uint8).numpy().tobytes())
                shared.require(int(reader.get_tensor(f'optimizer_{index}_step'))==len(rows)-1,'Exported Adam step')
        final_digests.append(digest.hexdigest())
        all_steps.append([dict(update=r['repetition'],start=t['start'],end=t['end'],loss=r['global_loss_contribution'])
            for r,t in zip(rows,intervals,strict=True) if not r['warmup']])
        for interval in intervals[1:]:
            events.append(dict(gpu=rank,flops=flops,start_min=interval['start'],start_max=interval['start'],
                end_min=interval['end'],end_max=interval['end']))
    shared.require(len(set(final_digests))==1 and final_digests[0]!=shared.INITIAL_SHA,
                   'All six native replicas must share genuinely updated parameters')
    shared.require(total_flops==2590246697959424,'The original E2B useful-work ledger must be conserved')
    steps=[dict(update=i,start=min(r['start'] for r in group),end=max(r['end'] for r in group),
                loss=sum(r['loss'] for r in group)) for i,group in enumerate(zip(*all_steps,strict=True),1)]
    return clock['start'],events,steps,power_reader(worker,actual['uuids']),[
        worker/'pm/block0'/f'gpu{i}/capture.jsonl' for i in range(6)],controller


def unsloth(job,plan):
    import torch
    from safetensors.torch import load_file
    worker=job/'worker'
    controller=json.loads((worker/'controller.json').read_text())
    summary=json.loads((worker/'consumer/run/result.json').read_text())
    shared.require(controller['passed'] and controller['closed'] and summary['passed'] and summary['closed']
        and controller['collector_exit_codes']==[[0]*6],'Unsloth closed all-six runtime/counters')
    native_worker=Path(plan['native_job'])/'worker'
    native_reports=json.loads((native_worker/'result.json').read_text())['per_rank']
    events=[];all_steps=[];clocks=[];digests=[]
    for rank in range(6):
        root=worker/'consumer/run'/f'rank{rank}'
        result=json.loads((root/'result.json').read_text())
        shared.require(result['passed'] and result['closed'] and result['initial_adapter_sha256']==shared.INITIAL_SHA
            and result['postupdate_adapter_sha256']!=shared.INITIAL_SHA,'Actual Unsloth adapter/gradient/update check')
        shared.require(result['actual_gpu_uuid']==plan['gpu_uuids'][rank], 'Each worker must own its assigned physical GPU')
        final=load_file(root/'final-adapter.safetensors')
        digest=hashlib.sha256()
        for key in plan['adapter_order']:
            shared.require(bool(torch.isfinite(final[key]).all()),'Finite exported Unsloth adapter')
            shared.require(final[key].dtype==torch.bfloat16 and final[key].shape[0 if key.endswith('lora_A') else 1]==32,
                           'Actual BF16 rank32 adapter tensors')
            digest.update(final[key].contiguous().view(torch.uint8).numpy().tobytes())
        shared.require(digest.hexdigest()==result['postupdate_adapter_sha256'],'Actual exported adapter digest')
        shared.require(abs(result['steps'][0]['loss_contribution']-plan['initial_loss_per_rank'][rank])<=.02,
                       'Matched initial response-only loss')
        if plan['attention_compatibility']:
            shared.require(set(result['attention_FP64_screens'])=={'256','512'}
                and all(v['passed'] for v in result['attention_FP64_screens'].values()),'Actual attention FP64 screens')
            for dimension,screen in result['attention_FP64_screens'].items():
                shared.require(screen==json.loads((root/f'attention-{dimension}-FP64.json').read_text())
                    and set(screen['comparisons'])=={'Y','actual_full_forward_Y','gQ','gK','gV'}
                    and all(r['finite'] and r['passed'] for r in screen['comparisons'].values()),
                    'Closed actual-input forward/all-input-gradient numerical evidence join')
        clocks.append(result['measurement_start']);digests.append(result['postupdate_adapter_sha256'])
        shared.require(result['measurement_end']-result['measurement_start']==900,'Unsloth exact900 clock')
        steps=[s for s in result['steps'] if not s['warmup']]
        shared.require([s['optimizer_step'] for s in steps]==list(range(1,len(steps)+1)),'Actual Unsloth Adam counts')
        optimizer=torch.load(root/'optimizer.pt',map_location='cpu',weights_only=True)
        shared.require(len(optimizer['state'])==len(plan['adapter_order']) and
            all(int(state['step'])==len(steps) for state in optimizer['state'].values()),'All exported Unsloth Adam steps')
        flops=next(r for r in native_reports if r['rank']==rank)['arithmetic']['useful_model_training_flops_estimate']
        events.extend(dict(gpu=rank,flops=flops,start_min=s['start'],start_max=s['start'],end_min=s['end'],end_max=s['end']) for s in steps)
        all_steps.append(steps)
    shared.require(len(set(clocks))==len(set(digests))==1,'One shared clock and one final replicated adapter')
    steps=[dict(update=i,start=min(r['start'] for r in group),end=max(r['end'] for r in group),
                loss=sum(r['loss_contribution'] for r in group)) for i,group in enumerate(zip(*all_steps,strict=True),1)]
    return clocks[0],events,steps,power_reader(worker,plan['gpu_uuids']),[
        worker/'pm/block0'/f'gpu{i}/capture.jsonl' for i in range(6)],controller


def analyze(job,arm):
    original_join=shared.source_join
    original_bindings=(shared.native,shared.unsloth,shared.INITIAL_SHA)
    def join(path):
        manifest,launch,plan=original_join(path)
        plan['inputs']=plan['dataset_path']
        if arm=='optimized':
            actual=json.loads((path/'worker/result.json').read_text())
            initial=next(r for r in actual['per_rank'] if r['rank']==0)['initial_adapter_sha256']
        else:
            initial=plan['initial_adapter_sha256']
        shared.INITIAL_SHA=initial
        return manifest,launch,plan
    shared.source_join=join;shared.native=native;shared.unsloth=unsloth
    try:
        result=shared.analyze(job,arm)
    finally:
        shared.source_join=original_join
        shared.native,shared.unsloth,shared.INITIAL_SHA=original_bindings
    counter_images=[]
    for gpu in range(6):
        directory=Path(job)/'worker/pm/block0'/f'gpu{gpu}'
        before,after=[directory/name for name in ('counter-image-before-final.bin','counter-image.bin')]
        digest=sha(before)
        shared.require(digest==sha(after),'Actual stopped counter-image bytes changed during finalization')
        counter_images.append(dict(gpu=gpu,sha256=digest,bytes=after.stat().st_size,unchanged=True))
    telemetry=list(csv.DictReader((Path(job)/'worker/telemetry.csv').open()))
    uuids=list(dict.fromkeys(row['uuid'] for row in telemetry))
    devices=[[row for row in telemetry if row['uuid']==uuid] for uuid in uuids]
    helper=shared.counter_helpers()
    board_windows=[dict(uuid=rows[0]['uuid'],start=float(rows[0]['monotonic_seconds']),
        end=float(rows[-1]['monotonic_seconds']),
        **helper['energy_delta'](rows,float(rows[0]['monotonic_seconds']),float(rows[-1]['monotonic_seconds'])))
        for rows in devices]
    begin=min(r['start'] for r in board_windows);end=max(r['end'] for r in board_windows)
    whole_energy=sum(r['energy_joules'] for r in board_windows)
    result.update(model='Gemma4 E2B BF16',parallelism='six DDP replicas; one original natural document per worker',
        stopped_counter_images=counter_images,
        whole_worker_telemetry=dict(start=begin,end=end,seconds=end-begin,gpu_energy_joules=whole_energy,
            per_gpu=board_windows,
            before_measurement_seconds=result['measurement_start']-begin,
            after_measurement_seconds=end-result['measurement_end'],
            scope='Sum of per-board first-to-last cumulative-energy deltas; each exact observed endpoint is retained. '
            'No endpoint interpolation over shutdown gaps. These per-board intervals include loading, warmup, export and finalization '
            'and have different endpoints; envelope seconds are separate from the exact common900s measurement. '
            'Queue wait/unsampled controller endpoints excluded; equal-quality cost unqualified.'),
        observer_scope='Completed whole-update host intervals enclose original CUDA synchronization and waits. '
        'Uniform work apportionment gives a point estimate; wholly contained/intersecting updates give deterministic bounds.',
        training_quality_qualified=False)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',type=Path);p.add_argument('--arm',choices=('optimized','unsloth'),required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Retain prior readout bytes')
    result=analyze(a.job,a.arm);write(a.output,result)
    print(json.dumps({k:v for k,v in result['averages'].items() if k!='per_gpu'},indent=2))
