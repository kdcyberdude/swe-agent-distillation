"""Held, one-pass CPU attribution of the closed immutable-layout update6 capture."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-current-layout-retained-profile-readout-resume-20261009-'
PREP, AP = (HERE/(PREFIX+x+'-v1.json') for x in ('preparation', 'admitted-plan'))
GPU_PREFIX = 'sft31-current-layout-retained-profile-resume-20261009-'
GPU_AP = HERE/(GPU_PREFIX+'admitted-plan-v1.json')
GPU_MF = HERE/(GPU_PREFIX+'manifest-admitted-v1.json')
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_layout_retained_update6_profile_resume_20261009_v1'
ART = JOB/'worker/candidate'
OLD = HERE/'sft31_current_cached6_profile_retained_readout_resume_20261009_v1.py'
CACHE_READER = HERE/'sft31-current-cached6-layout-reuse-readout-resume-20261009-reader-v2.py'
MAX_SMALL = 4*2**20


def require(value, message):
    if not value: raise ValueError(message)


def small(path):
    path = Path(path); require(path.stat().st_size <= MAX_SMALL, 'Small source/metadata cap: '+str(path))
    return path.read_bytes()


def pin(path):
    payload = small(path)
    return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))


def read(path): return json.loads(small(path))


def write(path, value):
    with Path(path).open('x') as f: json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def stat(path):
    s = Path(path).stat(); return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def lifted():
    """Reuse the actual bounded stream/parser; replace only cohort-dependent seams."""
    source = small(OLD).decode(); source = source[:source.index('\ndef main():')]
    changes = (
        ('launch_scopes={};direct=Counter()', 'launch_scopes={};launch_ancestors={};direct=Counter()'),
        ('            if candidates:\n                minimum=', '            if candidates:\n                launch_ancestors[corr]=[v[2] for v in candidates]\n                minimum='),
        ("if k=='nccl' and '/_backward_prefetch/' in launch_scopes[corr]", "if k=='nccl' and any('/_backward_prefetch/' in name for name in launch_ancestors.get(corr,()))"),
        ('source_label_count=len(labels),source_label_examples=', 'source_labels=labels,source_label_count=len(labels),source_label_examples='),
    )
    for before, after in changes:
        require(source.count(before) == 1, 'Exact inherited parser seam'); source = source.replace(before, after)
    scope = {'__file__': str(OLD), '__name__': 'held_retained_parser'}
    exec(compile(source, str(OLD)+':current_layout_seams', 'exec'), scope)
    scope['ART'] = ART
    cache = ast.parse(small(CACHE_READER).decode())
    function = next(n for n in cache.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_cache')
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(CACHE_READER)+':pure_cache_predicate', 'exec'), scope)
    scope.update(NATIVE_SHA='0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8',
        FORK_SHA='761e5912191c41879db20dbba7bc019f8f6606414789848f06e30d930a07cd9a', CAP=16535715840, GROUPS=240)
    return scope


def metadata(scope):
    plan, mf, outer, launch, job, child = (read(p) for p in (GPU_AP, GPU_MF, JOB/'receipt.json', JOB/'launch.json', JOB/'job.json', ART/'receipt.json'))
    ap_sha, mf_sha = pin(GPU_AP)['sha256'], pin(GPU_MF)['sha256']
    require(ap_sha == '9f1ff43bd2c33fa9c8091014e5bf90d323e091b251520d62fd6e8e07f6b1a8af'
        and mf_sha == '6a8eafa79d65e9cfdcadec4ce5a3507e9b8cb6e606d93537293e24aedde79a60', 'Exact actual profile AP/MF')
    require(job == mf and job['source_sha256'] == launch['source_sha256'] and launch['job_sha256'] == mf_sha,
        'Actual closed source/manifest join')
    require(job['source_sha256'] == {**plan['source_sha256'], str(GPU_AP): ap_sha}, 'Exact AP source closure')
    require(read(JOB/'worker/executed-plan.json') == plan and child['plan_SHA256'] == ap_sha,
        'Actual executed-plan/child join')
    require(outer['exit_code'] == child['exit_code'] == 0 and outer['reason'] == 'completed'
        and outer['timed_out'] is False and outer['gpus'] == launch['gpus'] == list(range(6)), 'Closed successful six-card diagnostic')
    controller = read(JOB/'worker/result.json')
    require(controller['order'] == ['candidate'] and controller['same_six_update_schedule'] is True
        and controller['arm_receipts'] == [child] and controller['performance_promotion'] is False,
        'One current candidate diagnostic, original six updates')
    root_review = plan['root_source_admission']; require(pin(root_review['path'])['sha256'] == root_review['sha256'], 'Actual root source admission pin')
    review = read(root_review['path']); qualification = review['current_layout_qualification']
    require(pin(qualification['path'])['sha256'] == qualification['sha256'], 'Actual prior candidate qualification pin')
    qualified = read(qualification['path'])
    require(qualified['operation'] == plan['current_candidate_binding']['operation']
        and qualified['performance_qualified'] is qualified['training_quality_qualified'] is True
        and qualified['fresh_training_quality_qualified'] is False
        and qualified['pilot_quality_reuse']['cache_immutable_source_and_actual_versions_verified'] is True,
        'Qualified immutable-layout source cohort, scoped reused pilot only')
    proof_ref = plan['source_proof']; require(pin(proof_ref['path'])['sha256'] == proof_ref['sha256'], 'Frozen whole-source inverse proof pin')
    proof = read(proof_ref['path']); require(proof['row_only_source_sha256'] == '2149ba52e102297516766c4d9fbbeb492a800bb400a3631c36109f8bb9e8241f'
        and proof['observed_SFT_source_sha256'] == '522f3312ca83417c0540bf1d16fa70fa72d3073d253fd5421f02861b2233a7b6', 'Exact row-only source inverse binding')
    rows, evidence = [], [pin(p) for p in (GPU_AP, GPU_MF, JOB/'job.json', JOB/'launch.json', JOB/'receipt.json',
        JOB/'worker/executed-plan.json', JOB/'worker/result.json', ART/'receipt.json', qualification['path'], root_review['path'], proof_ref['path'])]
    for rank in range(6):
        paths = [ART/name for name in (f'rank{rank}.boot.json', f'lease-startup-rank{rank}.json',
            f'packed-retention-rank{rank}.json', f'row-only-initializer-rank{rank}.json',
            f'layout-reuse-rank{rank}.json', f'rank{rank}.json', f'rank{rank}.critical-modules.json', f'rank{rank}.training-state.json')]
        boot, startup, runtime, init, cache, trajectory, companion, state = map(read, paths)
        witness = startup['queue_ancestor_lease_witness']
        require(startup['rank_PID'] == boot['pid'] == companion['pid'] == witness['rank_PID']
            and startup['rank'] == boot['rank'] == companion['rank'] == rank
            and startup['plan_sha256'] == runtime['plan_sha256'] == ap_sha
            and startup['entry_sha256'] == runtime['entry_sha256'] == plan['source_sha256'][str(HERE/(GPU_PREFIX+'worker-v1.py'))],
            'Rank actual PID/AP/entry joins')
        require(witness == runtime['queue_ancestor_lease_witness'] and witness['source_closure_exact'] is True
            and witness['conflict_probes_blocked'] == 7 and witness['outer_job_sha256'] == mf_sha
            and witness['boot_id'] == launch['boot_id'] == companion['boot_id'], 'Six exclusive ancestor leases and common actual boot')
        require(runtime['source_sha256'] == plan['source_sha256'] and runtime['completed'] is True
            and runtime['endpoint_updates'] == 6 and runtime['original_native_methods_restored'] is True,
            'Completed current source/native restoration')
        require('GPU-'+runtime['actual_UUID'] == launch['uuids'][rank] == plan['GPU_UUIDs'][rank], 'Exact allocated rank GPU identity')
        require(init['initializer_only'] is True and init['earned_full_state_proof'] == plan['earned_initializer_state_proof']
            and init['earned_full_state_proof']['all_six_state_and_aliases_exact'] is True, 'Exact earned row initializer, not control Boolean')
        scope['validate_cache'](cache, 'candidate', rank, plan_sha=ap_sha,
            helper_sha=plan['source_sha256'][str(HERE/'sft31-current-cached6-layout-reuse-resume-20261009-helper-v1.py')],
            final_cache=runtime['original_native_final_cache'])
        calls = companion['module_calls']
        require(companion['schema'] == 'sft31_complete_update_scalar_sources_v1'
            and companion['profile_update'] == 6 and companion['original_methods_restored'] is True
            and companion['executed_source_fork_sha256'] == runtime['executed_SFT_source_sha256'] == '522f3312ca83417c0540bf1d16fa70fa72d3073d253fd5421f02861b2233a7b6'
            and companion['tensor_values_captured'] == companion['tensor_references_retained'] == companion['new_CUDA_synchronization_calls'] == 0
            and all(companion[k] is False for k in ('record_shapes', 'with_stack', 'profile_memory', 'FunctionEvent_decoding', 'key_averages_table', 'prefetch_policy_modified')),
            'Actual passive scalar companion/source/settings')
        require([c['ordinal'] for c in calls] == list(range(len(calls))) and all(c['rank'] == rank and c['repetition'] == 6 for c in calls), 'Complete companion call ordinals')
        anchors = companion['clock_anchors']; require(set(anchors) == {'before_profile', 'after_profile'}, 'Both actual capture anchors')
        for anchor in anchors.values():
            require(all(type(anchor[k]) is int for k in ('monotonic_before_ns', 'realtime_ns', 'monotonic_after_ns'))
                and anchor['monotonic_before_ns'] <= anchor['monotonic_after_ns'], 'Bracketed host clocks')
        require(anchors['before_profile']['monotonic_after_ns'] < anchors['after_profile']['monotonic_before_ns']
            and anchors['before_profile']['realtime_ns'] < anchors['after_profile']['realtime_ns'], 'Ordered capture anchors')
        schedule = trajectory['rows']; require([r['repetition'] for r in schedule] == list(range(7))
            and [r['profiled'] for r in schedule] == [False]*6+[True]
            and [r['optimizer_step'] for r in schedule] == [1, 1, 2, 3, 4, 5, 6]
            and schedule[-1]['batch_sha256'] == plan['profile_policy']['batch_sha256'], 'Original warmup/reset/six-update trajectory')
        require(state['format'] == 'sft_local_adapter_adam_state_v1' and state['rank'] == rank and state['world_size'] == 6,
            'Final state metadata present; tensor payload intentionally unread')
        trace = ART/f'rank{rank}.trace.json'; require(stat(trace)[2] == companion['trace_bytes'] <= 512*2**20, 'Actual trace cap/companion bytes')
        evidence.extend(map(pin, paths))
        rows.append(dict(rank=rank, host_PID=boot['pid'], actual_GPU_UUID=launch['uuids'][rank], boot_id=companion['boot_id'], trace_path=str(trace),
            trace_stat=stat(trace), clock_anchors=anchors, companion_path=str(paths[6]), companion_call_count=len(calls),
            module_property_count=len(companion['module_properties']), executed_source_sha256=runtime['executed_SFT_source_sha256'],
            cache_groups=240, cache_cap_bytes=16535715840, cache_versions_restored_released=True,
            trajectory_update6=schedule[-1], final_state_metadata_only=True))
    return dict(job=str(JOB), source_lease_initializer_cache_joins=True, prior_candidate_qualification=qualification,
        profile_AP_SHA256=ap_sha, profile_MF_SHA256=mf_sha, outer_receipt=outer, child_receipt=child, evidence=evidence, ranks=rows)


def join(row, primitive):
    companion = read(primitive['companion_path']); labels = row.pop('source_labels')
    require(len(labels) == len(companion['module_calls']), 'All trace/companion source calls')
    for call in companion['module_calls']:
        value = labels[call['ordinal']]
        require(value == dict(label=call['label'], phase=call['source_phase'], module_name=call['module_name'], module_class=call['module_class']),
            'Exact rank/update/ordinal/name/class/phase companion join')
    row['status'] = 'CURRENT_LAYOUT_COMPLETE_UPDATE_SOURCE_JOINED_DIAGNOSTIC'
    row['companion_join'] = dict(all_calls_exact=True, calls=len(labels), module_properties=len(companion['module_properties']),
        input_metadata_scope='Captured scalar shape/stride/dtype/device only; no tensor values',
        native_properties_scope='Actual per-call layer/group_n/group_k', FSDP_properties_scope='Actual per-call module_fqn/training_state')
    header = row['trace_header']; base = header.get('baseTimeNanoseconds', header.get('baseTimeNs'))
    clock = dict(trace_baseTime_field='baseTimeNanoseconds' if 'baseTimeNanoseconds' in header else 'baseTimeNs' if 'baseTimeNs' in header else None,
        trace_baseTime_ns=base, trace_metadata_provenance='Actual streamed JSON header/footer, hashed in the same pass',
        boot_id=primitive['boot_id'], CPU_anchors=primitive['clock_anchors'], GPU_calibration_qualified=False,
        GPU_calibration_scope='Trace-mapped GPU intervals observed; CPU anchors/baseTime do not prove per-device clock calibration')
    clock['CPU_offset_brackets_ns'] = {k:[a['realtime_ns']-a['monotonic_after_ns'], a['realtime_ns']-a['monotonic_before_ns']]
        for k,a in primitive['clock_anchors'].items()}
    if type(base) is int:
        full = row['complete_update']; start = base+int(Decimal(str(full['start_trace_us']))*1000); end = base+int(Decimal(str(full['end_trace_us']))*1000)
        before, after = (primitive['clock_anchors'][k]['realtime_ns'] for k in ('before_profile', 'after_profile'))
        clock.update(observed_complete_update_ns=[start,end], CPU_trace_within_capture_bracket=before <= start <= end <= after,
            timestamp_conversion_scope='Trace microseconds as JSON-decoded numbers converted through decimal string; sub-ns truncation, upstream float precision unqualified',
            observed_complete_update_UTC=[datetime.fromtimestamp(x/1e9,timezone.utc).isoformat() for x in (start,end)],
            observed_complete_update_IST=[datetime.fromtimestamp(x/1e9,timezone(timedelta(hours=5,minutes=30))).isoformat() for x in (start,end)])
    else: clock.update(observed_complete_update_ns=None, CPU_trace_within_capture_bracket=None)
    row['clock_join'] = clock
    row['genuine_prefetch_observation']['binding_scope'] = 'Unique CUDA launch correlation with actual enclosing same-thread _backward_prefetch ancestor; not nearest-leaf only'
    row['limits'] = [
        'Exact scalar source joins qualify labels and metadata, not tensor arithmetic or quality. Diagnostic timing is not a performance promotion.',
        'Unique CUDA runtime correlation and same-thread source containment only; missing/ambiguous launches and indirect/autograd ownership remain unknown.',
        'Nested CPU preparation/layout intervals are not additive. Observed overlap does not establish removable critical time or predict gains.',
        'GPU idle means no tracked kernel/copy in this trace, not GPU availability or board telemetry.',
        'NCCL/copy durations and any reported copy bytes are not PCIe wire bandwidth or DRAM utilization. Kernel sums overlap; unions preserve wall-clock scope.',
        'Shared boot/CPU clock anchors/baseTime support observed host placement; cross-rank GPU critical paths remain unqualified without calibration evidence.',
        'Final state metadata is present; no tensor payload, numerical or fresh/broader quality qualification is performed by this reader.']
    return row


def main():
    cli=argparse.ArgumentParser(); cli.add_argument('--run', action='store_true'); cli.add_argument('--plan',type=Path); args=cli.parse_args()
    if not args.run: print('{"default_off":true,"framework_GPU_calls":0,"trace_reads":0}'); return
    require(args.plan == AP, 'Exact root-admitted CPU plan'); prep, plan = read(PREP), read(AP)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True,
        'Explicit root CPU-cost admission')
    require(set(plan) == set(prep) and all(plan[k] == v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')), 'Protected CPU cost/source/metadata pins')
    require(sorted(os.sched_getaffinity(0)) == [44] and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'CPU44/math1')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30)); signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU180s'))); signal.alarm(180)
    began=time.monotonic()
    for p,digest in plan['source_sha256'].items(): require(pin(p)['sha256']==digest, 'CPU reader source pin '+p)
    scope=lifted(); result=metadata(scope)
    require(result['evidence'] == plan['metadata_evidence'], 'Actual closed metadata pins unchanged')
    require([r['trace_stat'] for r in result['ranks']] == plan['trace_stats'], 'Raw trace stat identity before one-pass read')
    result.update(schema='sft31_current_layout_retained_complete_update6_readout_v1', refreshed_utc=datetime.now(timezone.utc).isoformat(),
        qualification=dict(performance=False,numerical=False,pilot_training_quality=False,broader_quality=False,physics_limit=False),
        DRAM_PCIe_bandwidth_utilization='unknown: no measured utilization counters', ranks=[])
    for rank,primitive in enumerate(plan['primitive_ranks']):
        row=join(scope['recover'](rank),primitive); require(stat(primitive['trace_path'])==primitive['trace_stat'], 'Trace immutable through scan')
        write(HERE/(PREFIX+f'rank{rank}-result-v1.json'),row); result['ranks'].append(row)
        print(json.dumps(dict(rank=rank,update_seconds=row['complete_update']['seconds'],GPU_idle_seconds=row['GPU_idle_union_seconds'],elapsed_seconds=time.monotonic()-began)),flush=True)
    result['cross_rank_clock_scope']=dict(common_boot=True,CPU_trace_bracket_checks=[r['clock_join']['CPU_trace_within_capture_bracket'] for r in result['ranks']],
        observed_host_intervals_ns=[r['clock_join'].get('observed_complete_update_ns') for r in result['ranks']],GPU_clock_calibration_qualified=False)
    result['CPU_resources']=dict(affinity=[44],math_threads=1,AS_limit_bytes=2**30,seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,trace_scan_passes_per_rank=1,framework_GPU_tensor_model_archive_calls=0)
    write(HERE/(PREFIX+'result-v1.json'),result); signal.alarm(0)


if __name__ == '__main__': main()
