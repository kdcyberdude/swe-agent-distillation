"""Default-off CPU joins for the actual isolated performance-only cached6 pair."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import sft31_row_only_cached6_pair_readout_resume_20261009_v1 as old
import sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1 as gpu

HERE, ROOT, require, read, sha, write = gpu.HERE, gpu.ROOT, gpu.require, gpu.read, gpu.sha, gpu.write
stats = old.stats
STEM = 'sft31-row-only-cached6-isolated-perf-readout-resume-20261009-'
VERSION = 'v1'
PREP, BOUND, AP = (HERE/(STEM+x+'-'+VERSION+'.json') for x in ('preparation','bound-preparation','admitted-plan'))
RESULT = HERE/(STEM+'result-'+VERSION+'.json')
PAIR = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_row_only_cached6_isolated_perf_pair_resume_20261009_v1'
ARMS = old.ARMS
ADAPTER_PROOFS = []


def lift(function, changes=(), **bindings):
    original = source = inspect.getsource(function)
    for before, after in changes:
        require(source.count(before)==1, 'Unique explicit reader seam: '+function.__name__)
        source = source.replace(before, after, 1)
    inverse = source
    for before, after in reversed(changes): inverse = inverse.replace(after, before, 1)
    require(inverse==original, 'Entire inherited reader/helper source inverse')
    ast.parse(source)
    namespace = {**function.__globals__, **bindings}
    exec(compile(source, __file__+':'+function.__name__, 'exec'), namespace)
    ADAPTER_PROOFS.append(dict(function=function.__name__, original_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_sha256=hashlib.sha256(source.encode()).hexdigest(), whole_source_inverse=True,
        seams=[dict(before=a, after=b) for a,b in changes], namespace_overrides=sorted(bindings)))
    return namespace[function.__name__]


protocol = lift(stats.derive_protocol, (
    ('item["path"] / "sources"', 'item["archive_root"] / "sources"'),
    ('    heldout = argument(command,"quality-inputs")\n    if pins.get(heldout) != argument(command,"quality-inputs-sha256"):\n        raise ValueError("Frozen heldout pin differs from launch")',
     '    if any(flag in command for flag in ("--quality-inputs", "--quality-inputs-sha256")):\n        raise ValueError("Performance-only launch must omit fresh quality flags")\n    heldout = item["quality_reference_path"]\n    if pins.get(heldout) != item["quality_reference_sha256"]:\n        raise ValueError("Inherited heldout fixture pin differs from declared reuse")'),
))
export = lift(stats.verify_export, (('item["path"]/"worker"', 'item["worker_path"]'),))
witness = lift(old.witness, PAIR=PAIR)
_outer = lift(old.outer, (('MATCHED_WARM_CHECKPOINT_CACHED6_LOADER_ONLY_PAIR_COMPLETED_PENDING_CPU_QUALIFICATION',
    'ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION'),), gpu=gpu, PAIR=PAIR)


def outer(binding):
    plan, job, launch, receipt, summary = _outer(binding)
    require(job['command']==[str(ROOT/'benchmarks/.venv/bin/python'),
        str(HERE/'sft31_row_only_cached6_isolated_perf_controller_resume_20261009_v1.py'),
        '--run','--plan',str(gpu.AP),'--output','{output}'], 'Exact new isolated outer controller/AP route')
    require(plan['performance_cohort']['quality_evaluation_included'] is False
        and plan['cost_decision']['maximum_new_heldout_forward_calls']==0, 'Actual performance-only six-update scope')
    return plan, job, launch, receipt, summary


def quality_reference(plan):
    prior = read(old.gpu.AP)
    require(plan['source_sha256'][str(old.gpu.AP)]==sha(old.gpu.AP)
        and prior['original_quality_policy']==plan['original_quality_policy'], 'Exact inherited quality policy/AP')
    argv = list(prior['worker_arguments_by_arm']['control'])
    require(argv==prior['worker_arguments_by_arm']['candidate'], 'Old matched workload contract')
    path, digest = stats.argument(argv,'quality-inputs'), stats.argument(argv,'quality-inputs-sha256')
    for flag in ('--quality-inputs','--quality-inputs-sha256'):
        index=argv.index(flag);del argv[index:index+2]
    require(argv==plan['worker_arguments_by_arm']['control']==plan['worker_arguments_by_arm']['candidate']
        and plan['source_sha256'][path]==digest==plan['original_quality_policy']['fixture_sha256'],
        'Only quality evaluation CLI omission; original represented training/objective unchanged')
    return path, digest


child = lift(old.child, (
    ("inner, receipt, config, warm, result, quality = [read(path/n) for n in ('launch.json','receipt.json','config.json','checkpoint-conditioning.json','result.json','quality.json')]",
     "inner, receipt, config, warm, result = [read(path/n) for n in ('launch.json','receipt.json','config.json','checkpoint-conditioning.json','result.json')]"),
    ('sft31_row_only_cached6_pair_rank_resume_20261009_v1.py', 'sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py'),
    ("and quality==result['heldout_quality'] and set(quality)=={'initial','update6'}\n            and all(q['inputs_sha256']==plan['original_quality_policy']['fixture_sha256'] for q in quality.values()), 'Original complete native cached6 and fresh heldout score')",
     "and result['heldout_quality'] is None and not (path/'quality.json').exists(), 'Original complete cached6 with no fresh heldout evaluation')"),
    ("item={'path':PAIR,'archive_root':PAIR,'worker_path':path,'job':{**job,'command':actual},'result':result,'quality':quality}",
     "quality_path, quality_sha = quality_reference(plan)\n    item={'path':PAIR,'archive_root':PAIR,'worker_path':path,'job':{**job,'command':actual},'result':result,'quality':None,\n          'quality_reference_path':quality_path,'quality_reference_sha256':quality_sha}"),
    ('verified_protocol=protocol(item);state_proofs=export(item);stats.verify_quality(quality)',
     'verified_protocol=protocol(item);state_proofs=export(item)'),
    ("stats.argument(actual,'quality-inputs')", "item['quality_reference_path']"),
    ("runtime['original_native_methods_restored'] is runtime['fresh_initial_and_final_NLL'] is True",
     "runtime['original_native_methods_restored'] is True and runtime['fresh_initial_and_final_NLL'] is False"),
    ('return dict(result=result,quality=quality,receipt=receipt,protocol=verified_protocol,exports=state_proofs,runtimes=runtimes)',
     'return dict(result=result,quality=None,receipt=receipt,protocol=verified_protocol,exports=state_proofs,runtimes=runtimes)'),
), gpu=gpu, PAIR=PAIR, protocol=protocol, export=export, witness=witness, quality_reference=quality_reference)


def pilot_reuse(plan, items):
    evidence=plan['pilot_quality_reuse']['evidence'];require(sha(evidence['path'])==evidence['sha256'], 'Earned pilot readout pin')
    prior=read(evidence['path'])
    require(prior['quality_qualified'] is prior['training_quality_qualified'] is True and prior['performance_qualified'] is False
        and prior['broader_quality_qualified'] is prior['numerical_qualified'] is False
        and all(c['original95_pass'] is True for c in prior['original95_quality_comparisons'].values())
        and Path(prior['operation']['job'])==old.PAIR and Path(prior['operation']['admitted_plan'])==old.gpu.AP,
        'Actual old earned pilot, unchanged original95/.01 policy; no old performance qualification')
    require(plan['pilot_quality_reuse']['earned_pilot'] is True and plan['pilot_quality_reuse']['fresh_pilot'] is False
        and plan['pilot_quality_reuse']['unchanged_quality_policy']==plan['original_quality_policy'], 'Honest reuse declaration')
    diagnostics={}
    for arm in ARMS:
        path=old.PAIR/'worker'/arm/'result.json';require(prior['evidence_SHA256'][str(path)]==sha(path), 'Old actual result/readout join')
        result=read(path);item=items[arm]
        require(result['measured_loop']==prior['performance'][arm]
            and all(result[k]==item['result'][k] for k in old.IDENTITY)
            and item['protocol']['scope']==prior['original_protocol']['scope']
            and item['protocol']['training_inputs_sha256']==prior['original_protocol']['training_inputs_sha256']
            and item['protocol']['heldout_inputs_sha256']==prior['original_protocol']['heldout_inputs_sha256'],
            'Old earned implementation and actual new source/objective/masks/hardware six-update contract')
        for rank in range(6):
            runtime_path=old.PAIR/'worker'/arm/f'packed-retention-rank{rank}.json'
            require(prior['evidence_SHA256'][str(runtime_path)]==sha(runtime_path), 'Old executed training source/readout pin')
            runtime=read(runtime_path)
            require(runtime['executed_SFT_source_sha256']==item['runtimes'][rank]['executed_SFT_source_sha256'], 'Same actual per-arm training implementation')
        diagnostics[arm]=dict(initial_adapter_hashes_equal=[a['initial_adapter_sha256']==b['initial_adapter_sha256']
            for a,b in zip(result['per_rank'],item['result']['per_rank'])],
            final_metadata_hashes_equal=[a['metadata_sha256']==b['metadata_sha256'] for a,b in zip(prior['full_export_proofs'][arm],item['exports'])],
            final_local_tensor_hashes_equal=[a['local_tensor_sha256']==b['local_tensor_sha256'] for a,b in zip(prior['full_export_proofs'][arm],item['exports'])])
    return dict(evidence=evidence, earned_old_pilot=True, fresh_pilot=False, scoped_reuse_supported=True,
        unchanged_source_protocol_initialization_and_Adam_export_contract_verified=True, floating_state_diagnostics=diagnostics,
        floating_hashes_are_not_quality_gates=True, broader_quality=False,
        scope='Reuse the earned implementation pilot for the same represented checkpoint, seed7 initialization, frozen six batches, masked objective, original optimizer and per-arm executed training source. Existing CLI omission removes state-restoring heldout evaluation only. New whole-child timings exclude quality evaluation; no fresh NLL or convergence observation.',
        cheapest_unresolved_check=plan['pilot_quality_reuse']['cheapest_unresolved_check'])


def isolation(evidence, binding, plan, receipt, items):
    require(set(evidence)=={'path','sha256'} and sha(evidence['path'])==evidence['sha256'], 'Pinned root isolation assessment')
    value=read(evidence['path'])
    require(value['schema']=='sft31_isolated_cached6_host_isolation_assessment_v1' and value['operation']==binding
        and value['outer_receipt']=={'path':str(PAIR/'receipt.json'),'sha256':sha(PAIR/'receipt.json')}
        and value['GPU_UUIDs']==plan['GPU_UUIDs'], 'Actual operation/receipt/hardware isolation join')
    start, end = [datetime.fromisoformat(value['quiet_window'][k]) for k in ('started_utc','finished_utc')]
    require(start<=datetime.fromisoformat(receipt['started_utc'])<datetime.fromisoformat(receipt['finished_utc'])<=end,
        'Root quiet window contains the actual outer pair interval')
    for arm in ARMS:
        expected={k:items[arm]['receipt'][k] for k in ('started_utc','finished_utc')}
        require(value['child_intervals'][arm]==expected, 'Actual measured child interval in isolation assessment')
    require(value['no_competing_GPU_jobs'] is True and value['no_competing_heavy_host_work'] is True
        and value['watcher_refresh_deferred'] is True and value['violations']==[] and value['no_duration_subtraction'] is True,
        'Explicit root observations of GPU/host isolation, watcher deferral and retained violations')
    require(value['evidence'], 'Actual root ownership/queue/maintenance evidence required')
    for item in value['evidence']: require(set(item)=={'path','sha256'} and sha(item['path'])==item['sha256'], 'Retained root observation pin')
    return dict(evidence=evidence, assessment=value,
        scope='Root observations plus actual ancestor leases, UUIDs and receipt intervals; compact maintenance is disclosed. Exclusive GPU leases alone do not establish host isolation. No duration is subtracted.')


def analyze(binding, host_work):
    plan,job,launch,receipt,summary=outer(binding)
    items={arm:child(arm,plan,job,launch) for arm in ARMS}
    require(summary['arm_receipts']==[items[a]['receipt'] for a in ARMS]
        and datetime.fromisoformat(items['candidate']['receipt']['finished_utc'])<=datetime.fromisoformat(items['control']['receipt']['started_utc']), 'Actual ordered complete nonoverlapping arms')
    a,b=[items[x]['result'] for x in ('control','candidate')]
    require(all(a[k]==b[k] for k in old.IDENTITY) and items['control']['protocol']==items['candidate']['protocol'], 'Fresh matching complete performance-only cohort')
    reused=pilot_reuse(plan,items);isolated=isolation(host_work,binding,plan,receipt,items)
    loops={arm:items[arm]['result']['measured_loop'] for arm in ARMS}
    require(all(x['updates']==6 and x['input_tokens']==58910 and x['target_tokens']==2365 for x in loops.values()), 'Exact comparable six-update denominators')
    whole={arm:items[arm]['receipt']['whole_child_wall_seconds'] for arm in ARMS}
    worker_bytes=sum(p.stat().st_size for p in (PAIR/'worker').rglob('*') if p.is_file())
    require(worker_bytes<=2*2**30, 'Actual final original2GiB worker artifact cap')
    return dict(schema='sft31_isolated_cached6_performance_only_readout_v1', created_utc=datetime.now(timezone.utc).isoformat(),
        status='ISOLATED_COMPARABLE_PERFORMANCE_WITH_SCOPED_EARNED_PILOT_REUSE', operation=binding,
        quality_qualified=True, training_quality_qualified=True, fresh_training_quality_qualified=False,
        numerical_qualified=False, broader_quality_qualified=False, performance_qualified=True,
        performance_qualification_status='ACTUAL_FRESH_COMPARABLE_ISOLATED_PERFORMANCE_ONLY_PAIR', automatic_promotion=False, physics_limit=False,
        pilot_quality_reuse=reused, concurrent_host_work=isolated, original_protocol=items['control']['protocol'],
        full_export_proofs={arm:items[arm]['exports'] for arm in ARMS}, heldout_never_trained=True,
        initializer_exact_state_proof_reused=plan['earned_initializer_state_proof'], source_adapter_proofs=ADAPTER_PROOFS,
        performance={arm:loops[arm] for arm in ('control','candidate')}, whole_child_wall_seconds=whole,
        outer_pair_wall_seconds=receipt['wall_seconds'], outer_pair_receipt=receipt,
        arms={arm:dict(job=str(PAIR),worker=str(PAIR/'worker'/arm),receipt=items[arm]['receipt']) for arm in ARMS},
        checkpoint_conditioning={arm:items[arm]['receipt']['checkpoint_conditioning'] for arm in ARMS},
        complete_child_board_energy={arm:items[arm]['receipt']['complete_child_board_energy'] for arm in ARMS},
        improvement=dict(loop_throughput_pct=100*(loops['candidate']['input_tokens_per_second']/loops['control']['input_tokens_per_second']-1),
            whole_child_time_reduction_pct=100*(1-whole['candidate']/whole['control']),
            loop_energy_reduction_pct=100*(1-loops['candidate']['joules']/loops['control']['joules']) if all(x['joules'] is not None for x in loops.values()) else None),
        equivalent_quality_observation=None, final_worker_bytes=worker_bytes,
        limits='One candidate-first/control-second six-update pair. Loop excludes setup/warmup/export; whole-child includes launch, initialization, warmup, loop, export and cleanup but excludes checkpoint conditioning and heldout quality evaluation. Outer pair includes both children and conditioning. Only this fresh control is the timing baseline. Old NLL-inclusive children and historical838s are incomparable. Board energy covers GPUs0–5 including graphics/idle, excludes CPU/RAM/PSU. Old pilot reused for unchanged implementation; no fresh NLL, earliest quality crossing, broad quality, multi-seed or hardware-limit result.')


admission = lift(old.admission, PREP=PREP, BOUND=BOUND, AP=AP)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.output==RESULT and not RESULT.exists() and len(os.sched_getaffinity(0))==1
        and not os.environ.get('CUDA_VISIBLE_DEVICES') and all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'One-core CPU-only append-only reader')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded180s CPU readout')));signal.alarm(180)
    began=time.monotonic();plan=admission(args.plan);result=analyze(plan['operation'],plan['concurrent_host_work'])
    result['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),math_threads=1,seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0)
    require(result['CPU_resources']['peak_RSS_bytes']<=2**30 and not any(x in sys.modules for x in ('torch','vllm','transformers')), 'Bounded no-framework readout')
    result['evidence_SHA256']={**plan['source_sha256'],**plan['actual_outputs'],str(AP):sha(AP)}
    require(len(json.dumps(result))<2*2**20, 'Compact result metadata')
    write(RESULT,result);signal.alarm(0);print(result['status'])


if __name__=='__main__':main()
