"""Closed 900-second SFT hardware readout; retain raw evidence and uncertainty."""
import argparse
import ast
import bisect
import csv
import importlib.util
import inspect
import json
import math
from pathlib import Path

try:
    from .common import INITIAL_SHA, PEAKS, sha, write
except ImportError:
    from common import INITIAL_SHA, PEAKS, sha, write

HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def counter_helpers():
    path = HERE.parent/'rl_baselines/readout.py'
    names = {'overlap', 'energy_delta', 'byte_window'}
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require(len(selected) == 3, 'Retained hardware helper API changed')
    namespace = dict(globals())
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def source_join(job):
    manifest, launch, receipt = [json.loads((job/n).read_text()) for n in ('job.json','launch.json','receipt.json')]
    require(receipt['exit_code'] == 0 and receipt['finished_utc'], 'A successfully closed queue job is required')
    require(manifest['gpus'] == launch['gpus'] == list(range(6))
        and launch['job_sha256'] == sha(job/'job.json')
        and launch['source_sha256'] == manifest['source_sha256'], 'Exclusive six-GPU source/launch join failed')
    for name, digest in manifest['source_sha256'].items():
        require(sha(job/'sources'/digest) == digest, 'Archived source changed: '+name)
    plan_name = manifest['command'][3]
    plan = json.loads((job/'sources'/manifest['source_sha256'][plan_name]).read_text())
    return manifest, launch, plan


def native(job, plan):
    worker = job/'worker'
    summary = json.loads((worker/'summary.json').read_text())
    require(plan['minimum_seconds']==900 and plan['operation']['context_cap']==32768,
            'The new native cohort must declare900 seconds and32K')
    actual = json.loads((worker/'result.json').read_text())
    require(actual['inputs_sha256']==sha(plan['inputs']), 'Actual native dataset differs from the pinned fixture')
    require(summary['passed'] and not summary['energy_capture_error']
        and summary['collector_exit_codes'] == {str(i):0 for i in range(6)}, 'Native runtime/counter close failed')
    reader = load(HERE.parent/'large_sft_readout.py', 'sft_original_validator')
    source = inspect.getsource(reader.validate_observer)
    for old, new in [('600_000_000_000','900_000_000_000'), ('== 600','== 900')]:
        require(source.count(old) == 1, 'Original observer validation seam changed')
        source = source.replace(old, new, 1)
    namespace = dict(vars(reader)); exec(compile(source, str(__file__)+':validate900','exec'), namespace)
    ranks, events, steps, starts = [], [], [], []
    for rank in range(6):
        r = json.loads((worker/f'rank{rank}.result.json').read_text())
        rows = json.loads((worker/f'rank{rank}.json').read_text())['rows']
        observation = json.loads((worker/f'rank{rank}.SFT600-observer.json').read_text())
        require(namespace['validate_observer'](observation,r,rows,rank,plan)
            and observation['capture_complete'], 'Native useful-work observation is incomplete')
        require(r['original_adapter_sha256'] == INITIAL_SHA
            and r['postupdate_adapter_sha256'] != INITIAL_SHA, 'Common native initialization/update check failed')
        ranks.append(r); starts.append(observation['common_start_ns']/1e9)
        for e in observation['records']:
            events.append(dict(gpu=rank, flops=e['useful_flops'],
                start_min=e['start_ns_min']/1e9, start_max=e['start_ns_max']/1e9,
                end_min=e['end_ns_min']/1e9, end_max=e['end_ns_max']/1e9))
        steps.append(rows[1:])
    require(len(set(starts)) == 1 and len({r['postupdate_adapter_sha256'] for r in ranks}) == 1,
            'All six ranks must share the measurement start and final adapter')
    result_steps = []
    for index, rows in enumerate(zip(*steps, strict=True), 1):
        result_steps.append(dict(update=index,
            start=min(r['start_monotonic_seconds'] for r in rows),
            end=max(r['stop_monotonic_seconds'] for r in rows),
            loss=math.fsum(r['global_loss_contribution'] for r in rows)))
    energy = reader.energy_samples([json.loads(line) for line in (worker/'energy.jsonl').read_text().splitlines()],plan['GPU_UUIDs'])
    def power(low, high):
        bounds = reader.energy_interval(energy,round(low*1e9),round(high*1e9))
        require(bounds['boundary_brackets_complete'], 'Energy boundaries are not bracketed')
        return [dict(mean_power_watts=(r['joules_lower']+r['joules_upper'])/2/(high-low),
            energy_joules_lower=r['joules_lower'], energy_joules_upper=r['joules_upper']) for r in bounds['per_GPU']]
    paths = [worker/'pm'/f'gpu{i}'/'capture.jsonl' for i in range(6)]
    return starts[0], events, result_steps, power, paths, summary


def device_work(config, shapes, tokens, targets, device_map):
    work = [0]*6
    for stem, (outputs, inputs) in shapes.items():
        index = int(stem.split('layers.')[1].split('.')[0])
        gpu = device_map[f'model.language_model.layers.{index}']
        first = index == 0 and stem.endswith(('q_proj','k_proj','v_proj'))
        work[gpu] += 2*tokens*outputs*inputs*(1 if first else 2)
        if stem.endswith(('q_proj','v_proj')):
            work[gpu] += 2*tokens*inputs*32*(2 if index == 0 else 3)+6*tokens*32*outputs
    for index, kind in enumerate(config['layer_types']):
        local = kind == 'sliding_attention'
        window = min(tokens,config['sliding_window']) if local else tokens
        pairs = window*(window+1)//2+max(0,tokens-window)*window
        dim = config['head_dim'] if local else config['global_head_dim']
        work[device_map[f'model.language_model.layers.{index}']] += (10 if index == 0 else 12)*config['num_attention_heads']*dim*pairs
    work[device_map['lm_head']] += 4*targets*config['vocab_size']*config['hidden_size']
    return work


def unsloth(job, plan):
    from safetensors import safe_open
    worker = job/'worker'
    controller = json.loads((worker/'controller.json').read_text())
    result = json.loads((worker/'consumer/run/result.json').read_text())
    require(controller['passed'] and controller['closed'] and result['passed'] and result['closed']
        and controller['collector_exit_codes'] == [[0]*6], 'Unsloth runtime/counter close failed')
    require(result['original_adapter_sha256'] == INITIAL_SHA and result['postupdate_adapter_sha256'] != INITIAL_SHA,
            'Common initialized adapter or genuine Unsloth update check failed')
    screens=result['attention_FP64_screens']
    require(set(screens)=={'256','512'},'Both real-input attention screens are required')
    for dimension,record in screens.items():
        require(record==json.loads((worker/'consumer/run'/f'attention-{dimension}-FP64.json').read_text())
            and record['passed'] and set(record['comparisons'])=={'Y','actual_full_forward_Y','gQ','gK','gV'}
            and all(row['finite'] and row['passed'] for row in record['comparisons'].values()),
            'The retained actual-input forward/all-input-gradient FP64 screen failed')
    require(abs(result['steps'][0]['loss']-plan['initial_loss_reference'])<=plan['initial_loss_absolute_tolerance'],
            'Initial full-batch loss must match the native objective within the predeclared margin')
    require(result['dataset_sha256'] == plan['dataset_sha256'] and result['target_tokens_per_update'] == 2027,
            'Unsloth data/response denominator changed')
    require(abs(result['measurement_end']-result['measurement_start']-900)<1e-6,
            'Unsloth must retain its exact900-second measurement window')
    require([u.lower().removeprefix('gpu-') for u in result['gpu_uuids']] ==
            [u.lower().removeprefix('gpu-') for u in plan['gpu_uuids']], 'Unsloth UUID mismatch')
    for key, device in plan['device_map'].items():
        require(str(device) == result['actual_device_map'][key], 'Actual model sharding differs from the declared baseline')
    config = json.loads((Path(plan['model_path'])/'config.json').read_text())['text_config']
    shapes = {}
    with safe_open(Path(plan['model_path'])/'model.safetensors',framework='pt') as reader:
        for key in reader.keys():
            if key.startswith('model.language_model.layers.') and key.endswith('.weight_shape'):
                shapes[key.removesuffix('.weight_shape')] = reader.get_tensor(key).tolist()
    data = json.loads(Path(plan['dataset_path']).read_text())
    events = []
    for e in result['events']:
        row = data['examples'][e['example']]
        work = device_work(config,shapes,len(row['input_ids']),row['target_tokens'],plan['device_map'])
        require(sum(work) == e['useful_flops_estimate'], 'Useful per-device work must conserve the original total')
        events.extend(dict(gpu=i,flops=f,start_min=e['start'],start_max=e['start'],end_min=e['end'],end_max=e['end'])
                      for i,f in enumerate(work))
    telemetry = list(csv.DictReader((worker/'telemetry.csv').open()))
    helper = counter_helpers()
    def power(low, high):
        return [dict(mean_power_watts=helper['energy_delta']([r for r in telemetry if r['uuid']==uuid],low,high)['energy_joules']/(high-low))
                for uuid in plan['gpu_uuids']]
    paths = [worker/'pm/block0'/f'gpu{i}'/'capture.jsonl' for i in range(6)]
    return result['measurement_start'], events, [s for s in result['steps'] if not s['warmup']], power, paths, controller


def flops(events, low, high):
    point = lower = upper = 0
    for e in events:
        if e['start_min'] >= low and e['end_max'] <= high:
            lower += e['flops']
        if e['start_min'] < high and e['end_max'] > low:
            upper += e['flops']
        a = (e['start_min']+e['start_max'])/2; b = (e['end_min']+e['end_max'])/2
        if b>a:
            point += e['flops']*max(0,min(b,high)-max(a,low))/(b-a)
    return dict(useful_flops_estimate=point,useful_flops_lower=lower,useful_flops_upper=upper)


def analyze(job, arm):
    job = Path(job).resolve()
    manifest, launch, plan = source_join(job)
    low, events, steps, power, paths, controller = (native if arm == 'optimized' else unsloth)(job,plan)
    high = low+900
    require(steps and max(s['end'] for s in steps) >= high, 'Actual post-warmup training must span all900 seconds')
    complete = sum(low<=s['start'] and s['end']<=high for s in steps)
    require(complete>0, 'No complete supervised optimizer update fits within the900-second window')
    helper = counter_helpers()
    raw = [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
    report = dict(arm=arm,job=str(job),window_seconds=900,measurement_start=low,measurement_end=high,
        dataset_sha256=sha(plan['inputs']) if arm=='optimized' else plan['dataset_sha256'],
        checkpoint_identity=plan['checkpoint_identity'],
        fully_contained_optimizer_updates=complete,controller=controller,source_archive_join=True,
        complete_update_900_qualified=complete>0,hardware_window_qualified=True,
        initial_adapter_sha256=INITIAL_SHA,windows=[],steps=steps,
        mfu_kind='Algorithmic useful matrix estimate, dense BF16 peak; excludes replay/padding/frozen weight gradients. '
                 'Point curves apportion work uniformly inside observed intervals; containment/intersection bounds are also retained.',
        bandwidth_kind='Measured CUPTI DRAM read+write bytes; every minute>=99% coverage and immutable finalization required',
        power_kind='Sum of six GPU board cumulative-energy deltas; CPU/RAM/PSU outside scope',
        training_quality_qualified=False,hardware_helpers_sha256=sha(HERE.parent/'rl_baselines/readout.py'))
    def window(a,b):
        duration=b-a; powers=power(a,b); devices=[]
        for i in range(6):
            work = flops([e for e in events if e['gpu']==i],a,b)
            counters=helper['byte_window'](raw[i],a,b)
            devices.append(dict(gpu=i,uuid=launch['uuids'][i],**work,**counters,**powers[i],
                mfu_pct=100*work['useful_flops_estimate']/(PEAKS[i]*1e12*duration),
                mfu_lower_pct=100*work['useful_flops_lower']/(PEAKS[i]*1e12*duration),
                mfu_upper_pct=100*work['useful_flops_upper']/(PEAKS[i]*1e12*duration)))
        total = flops(events,a,b)
        return dict(offset_start_seconds=a-low,offset_end_seconds=b-low,per_gpu=devices,
            mfu_pct=100*total['useful_flops_estimate']/(sum(PEAKS)*1e12*duration),
            mfu_lower_pct=100*total['useful_flops_lower']/(sum(PEAKS)*1e12*duration),
            mfu_upper_pct=100*total['useful_flops_upper']/(sum(PEAKS)*1e12*duration),
            dram_gb_s=sum(d['dram_gb_s'] for d in devices),
            pcie_gb_s=sum(d['pcie_read_gb_s']+d['pcie_write_gb_s'] for d in devices),
            mean_power_watts=sum(d['mean_power_watts'] for d in devices),
            completed_updates=sum(a<s['end']<=b for s in steps),
            useful_input_tokens_per_second_estimate=sum(192830*max(0,min(s['end'],b)-max(s['start'],a))/(s['end']-s['start']) for s in steps)/duration)
    for minute in range(15):
        report['windows'].append(window(low+minute*60,low+(minute+1)*60))
    report['averages'] = window(low,high)
    report['averages']['gpu_energy_joules'] = report['averages']['mean_power_watts']*900
    report['evidence_sha256'] = {str(p):sha(p) for p in [job/'receipt.json',job/'job.json',job/'launch.json',*paths]}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',type=Path)
    parser.add_argument('--arm',choices=('optimized','unsloth'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    require(not args.output.exists(),'Retain prior readout bytes')
    value=analyze(args.job,args.arm); write(args.output,value)
    print(json.dumps({k:v for k,v in value['averages'].items() if k!='per_gpu'},indent=2))
