"""Source-derived 48-update cache readout; quality reuse requires exact 48 states."""
import argparse
import ast
import copy
from datetime import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_sft_critical_path_av_cache_readout_resume_20261008 as pilot
import e2b_fused_norm_milestone48_readout_resume_20261008 as milestone
import e2b_sft_av_cache48_resume_20261008 as worker

HERE, require, stats, joint = pilot.HERE, pilot.require, pilot.stats, pilot.joint
PREP = HERE / 'e2b-sft-av-cache48-readout-resume-20261008-preparation-v1.json'
ADMITTED = HERE / 'e2b-sft-av-cache48-readout-resume-20261008-admitted-plan-v2.json'
DERIVATIONS = {}


def derive(function, changes):
    source = inspect.getsource(function)
    changed = source
    for before, after in changes:
        require(changed.count(before) == 1 and after not in changed,
                'Exact 48-update reader seam changed: ' + before)
        changed = changed.replace(before, after, 1)
    restored = changed
    for before, after in reversed(changes):
        restored = restored.replace(after, before, 1)
    require(restored == source, 'Reader changed beyond declared count/representation seams')
    namespace = dict(function.__globals__)
    exec(compile(changed, str(Path(__file__)) + ':' + function.__name__, 'exec'), namespace)
    DERIVATIONS[function.__name__] = dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                                       changes=changes, inverse_source_exact=True)
    return namespace[function.__name__]


def selected_runtime(item, plan, digest, rows, layers):
    # Preserve the original selected-runtime extraction, changing three counts.
    source = inspect.getsource(pilot.previous.selected.inherited.admit)
    for before, after in [('239 * 7', '239 * 49'), ('layers * 14', 'layers * 98'),
                          ('layers * 7', 'layers * 49')]:
        require(source.count(before) == 1, 'Original selected-runtime count seam changed')
        source = source.replace(before, after, 1)
    body = ast.parse(source).body[0].body
    start = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'runtime' for target in node.targets))
    tail = copy.deepcopy(body[start:])
    require(isinstance(tail[1], ast.Expr) and tail[1].value.func.id == 'mul_witnesses',
            'Original selected-runtime extraction seam changed')
    tail.pop(1)
    tail[0].value.generators[0].iter.elts.pop(0)
    tail[-1] = ast.Return(value=ast.Name(id='runtime', ctx=ast.Load()))
    fn = ast.FunctionDef(name='selected', args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg=n) for n in ('item', 'plan', 'digest', 'rows', 'layers', 'original')],
        kwonlyargs=[], kw_defaults=[], defaults=[]), body=tail, decorator_list=[])
    namespace = dict(vars(pilot.previous.selected.inherited))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                 'original_selected_runtime_49_passes', 'exec'), namespace)
    return namespace['selected'](item, plan, digest, rows, layers, joint.original_arguments(item, plan))


def prepare_helpers():
    require(stats.sha(Path(pilot.__file__)) == '5ce2219e1ed2b1b717064730aaa4a50cf6af0c1069ad5fa9424dff90a73778a0',
            'Frozen prospective AV pilot reader changed')
    original_verify = joint.verify_training
    derived_verify = milestone.derive(original_verify, [
        ("argument(original, 'repeats') == '6'", "argument(original, 'repeats') == '48'"),
        ("len(result['aggregate']) == 6", "len(result['aggregate']) == 48"),
        ("scope['measured_batch_indices'] == list(range(6))", "scope['measured_batch_indices'] == list(range(6)) * 8"),
        ("len(rank_rows) == 7", "len(rank_rows) == 49"),
        ("max(0, index - 1)", "max(0, index - 1) % 6"),
        ("fixture['batches'][index]", "fixture['batches'][index % 6]"),
        ("aggregate['batch_index'] == index", "aggregate['batch_index'] == index % 6"),
        ("batch_sha[index]", "batch_sha[index % 6]"),
        ("loop['updates'] == 6", "loop['updates'] == 48"),
        ("loop['input_tokens'] == 274440", "loop['input_tokens'] == 2195520"),
        ("loop['target_tokens'] == 4679", "loop['target_tokens'] == 37432"),
        ("274440 / seconds", "2195520 / seconds"), ("4679 / seconds", "37432 / seconds"),
        ("seconds / 6", "seconds / 48"), ("2530043430322176", "20240347442577408")])
    joint.verify_training = derived_verify
    joint.verify_compact = derive(joint.verify_compact, [('layers * 7', 'layers * 49')])
    joint.verify_states = derive(joint.verify_states, [('value == 6.0', 'value == 48.0'), ("'Adam_step': 6", "'Adam_step': 48")])
    trajectory = derive(pilot.exact.exact_trajectory, [("len(old_rank['rows']) == len(new_rank['rows']) == 7",
                                                      "len(old_rank['rows']) == len(new_rank['rows']) == 49")])
    pilot.ENTRY = str(Path(worker.__file__).resolve())
    pilot.ENTRY_SHA = stats.sha(Path(worker.__file__))
    pilot.cache = worker
    pilot.cache_witnesses = derive(pilot.cache_witnesses, [("v['UUID']==plan['uuids'][rank]", "'GPU-'+v['UUID']==plan['uuids'][rank]"),
        ("v['wall_seconds']<=90", "v['wall_seconds']<=240"), ('len(records)==245', 'len(records)==1715')])
    pilot.previous.selected.selected_runtime = selected_runtime
    pilot.previous.softmax_witnesses = derive(pilot.previous.softmax_witnesses, [('35*7', '35*49'), ('35*14', '35*98')])
    return trajectory


def analyze(plan):
    trajectory = prepare_helpers()
    anchor = pilot.pin(plan['milestone48_admission'])
    require(anchor['milestone48_training_quality_supported'] is True,
            'Retained original 48-update quality admission required')
    reference = stats.load_job(Path(plan['reference_job']))
    for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json', 'worker/quality.json'):
        path = reference['path'] / name
        require(stats.sha(path) == anchor['evidence_sha256'][str(path)], 'Retained 48-update reference changed')
    saved = anchor['state_inventory']['fused']
    require(stats.sha(Path(saved['full_adapters']['path'])) == saved['full_adapters']['sha256'],
            'Original scored 48-update adapter changed')
    for rank in saved['ranks']:
        for suffix, key in [('training-state', 'training_state_sha256'), ('gradients', 'final_gradient_sha256')]:
            require(stats.sha(reference['path'] / f"worker/rank{rank['rank']}.{suffix}.safetensors") == rank[key],
                    'Original qualified Adam48/update1 payload changed')
    pairs, runtimes, states, plans = {}, {}, {}, {}
    for arm in ('native', 'av'):
        item = pairs[arm] = stats.load_job(Path(plan['jobs'][arm]))
        plans[arm], expected, runtimes[arm] = pilot.admit(item, arm, plan)
        comparator = reference if arm == 'native' else pairs['native']
        trajectory(comparator, item, 'native')
        states[arm] = joint.verify_states(comparator, item, expected)
        require(states[arm]['full_adapters']['bytes_equal'] is True and len(states[arm]['ranks']) == 6
                and all(v['training_state']['bytes_equal'] is True and v['final_gradients']['bytes_equal'] is True
                        and v['Adam_step'] == 48 for v in states[arm]['ranks']),
                'Full adapter/Adam48/update1 arrays must be exact before quality reuse')
    a, b = pairs['native'], pairs['av']
    joint.compare_identity(a, b)
    for key in ('gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib', 'max_gpu_memory_mib', 'environment', 'timeout_seconds', 'kind', 'diagnostic_timing', 'decision'):
        require(a['job'][key] == b['job'][key], 'Controlled 48-update resources differ')
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(a['launch'][key] == b['launch'][key], 'Controlled 48-update environment differs')
    require(datetime.fromisoformat(a['receipt']['finished_utc']) <= datetime.fromisoformat(b['launch']['started_utc'])
            and sum(x['receipt']['wall_seconds'] for x in pairs.values()) <= 480, '48-update arms overlap or exceed budget')
    memory = []
    for native, candidate in zip(runtimes['native']['attention_AV'], runtimes['av']['attention_AV']):
        growth = candidate['peak_reserved_GPU_bytes'] - native['peak_reserved_GPU_bytes']
        if candidate['candidate_active']:
            require(growth <= plans['av']['cache_configuration']['extra_peak_reserved_over_control_byte_limit'],
                    '48-update cache allocator growth exceeds original allowance')
        memory.append(dict(rank=candidate['rank'], peak_reserved_growth_bytes=growth))
    loops = [v['result']['measured_loop'] for v in (a, b)]
    return dict(schema='e2b_attention_AV_cache_exact_milestone48_readout_v1', status='EXACT_48_UPDATE_REFERENCE_CONTROL_CANDIDATE_STATES_VERIFIED',
        all294_loss_full100_gradient_hash_rows_exact=True, all100_adapters_allrank400Adam48_update1_arrays_exact=True,
        states=states, runtimes=runtimes, memory=memory, quality_reuse=dict(eligible=True, new_quality_calls=0,
        milestone48_admission=plan['milestone48_admission'], populations=anchor['quality']['populations']),
        performance=dict(native=loops[0], AV_cache=loops[1], throughput_change_pct=100*(loops[1]['input_tokens_per_second']/loops[0]['input_tokens_per_second']-1),
                         time_change_pct=100*(loops[1]['seconds']/loops[0]['seconds']-1), energy_change_pct=100*(loops[1]['joules']/loops[0]['joules']-1)),
        complete_worker_seconds={arm:pairs[arm]['receipt']['wall_seconds'] for arm in pairs},
        source_derivations=DERIVATIONS, training_source_derivations=milestone.DERIVATIONS,
        minimum_time_energy_to_equivalent_quality=None, physical_limit_proven=False, automatic_promotion=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_GPU_calls":0}');return
    require(args.plan.resolve()==ADMITTED and not args.output.exists(), 'Exact fresh root CPU admission required')
    plan=stats.read(args.plan);prepared=stats.read(PREP)
    mutable={'default_off','dispatch_admitted','manifests','admitted_plan_sha256','root_source_admission','root_source_review_contract','extra_predeclared_source_pins'}
    require(set(plan)==set(prepared) and plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['reader_sha256']==stats.sha(Path(__file__)), '48-update CPU source/field admission required')
    for key,value in prepared.items():
        if key not in mutable:require(plan[key]==value,'Protected 48-update CPU preparation changed')
    for path,digest in plan['source_sha256'].items():require(stats.sha(Path(path))==digest,'Frozen 48-update CPU source changed')
    os.environ['CUDA_VISIBLE_DEVICES']='';os.sched_setaffinity(0,{47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('48-update readout110s')));signal.alarm(110);start=time.monotonic()
    result=analyze(plan);require('torch' not in sys.modules and 'numpy' not in sys.modules,'Framework entered CPU reader')
    result['CPU_resources']=dict(seconds=time.monotonic()-start,affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status=result['status'],performance=result['performance'])))


if __name__=='__main__':main()
