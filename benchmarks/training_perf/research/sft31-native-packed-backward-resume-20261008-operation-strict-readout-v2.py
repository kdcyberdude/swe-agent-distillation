"""Independent CPU audit of the one completed targeted cache operation."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU readout110s')))
signal.alarm(110)
start = time.monotonic()
HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-native-packed-backward-resume-20261008-'
ROOT = HERE.parents[2]
sources, checks = {}, []


def sha(path):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    sources[str(path.resolve())] = digest
    return digest


def read(path):
    assert Path(path).stat().st_size < 8 * 1024**2
    sha(path)
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise RuntimeError(message)
    checks.append(message)


report = {'schema': 'sft31_hot_native_cache_operation_actual_strict_audit_v2', 'status': 'FAILED'}
try:
    sha(__file__)
    ap = HERE / (PREFIX + 'operation-admitted-plan-v2.json')
    mp = HERE / (PREFIX + 'operation-manifest-v2.json')
    require(sha(ap) == '03a7512e2fd330ffd1dea3f819c3107f9184ab912cd5371a61450f671e8ef3ac'
            and sha(mp) == 'c8ca55f26d90b21eb87a82db21e3b4b4ba19f2bd73463ab7fdc4a3ea7c9ac25b', 'Exact root-admitted operation and manifest pins')
    pp = HERE / (PREFIX + 'operation-preparation-v2.json')
    prep, plan, mf = read(pp), read(ap), read(mp)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and set(plan) - set(prep) == {'root_source_admission'}, 'Explicit exact root GPU admission')
    require(all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed', 'source_sha256')),
            'Every protected preparation field unchanged')
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and sha(review['path']) == review['sha256'], 'Actual root source review pin')
    require(plan['source_sha256'] == {**prep['source_sha256'], str(pp): sha(pp), review['path']: review['sha256']},
            'Exact root plan source closure')
    label = next(iter(prep['queue_templates']))
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label
    closure = {**plan['source_sha256'], **plan['fixture_sha256'], str(ap): sha(ap)}
    launch, receipt, actual = read(job / 'launch.json'), read(job / 'receipt.json'), read(job / 'job.json')
    require(actual == mf and sha(job / 'job.json') == launch['job_sha256']
            and mf['source_sha256'] == launch['source_sha256'] == closure, 'Exact actual manifest, launch and archive inventory')
    template = prep['queue_templates'][label]
    require(template['default_off'] is True and mf['default_off'] is False
            and template['dispatch_allowed'] is mf['dispatch_allowed'] is True,
            'Single pre-execution root-admitted informational default_off transition')
    expected_manifest = {**template, 'default_off': False}
    require({k: v for k, v in mf.items() if k != 'source_sha256'}
            == {k: v for k, v in expected_manifest.items() if k != 'source_sha256'},
            'Exact prepared queue command, resources and metadata after declared admission flag transition')
    prior_audit = HERE / (PREFIX + 'operation-strict-readout-result-v1.json')
    require(sha(prior_audit) == 'd2f6fdfa2ebafe25cf19772762cd6ec3382a8762e1cbb2450c99ceaccee0f077',
            'Original audit failure preserved')
    report['admission_metadata_difference'] = {'field': 'default_off', 'prepared': True, 'actual': False,
        'pre_execution_root_exact_manifest_sha256': sources[str(mp)],
        'pre_execution_root_exact_plan_sha256': sources[str(ap)],
        'effective_command_source_resource_changes': False,
        'prior_failed_audit': {'path': str(prior_audit), 'sha256': sources[str(prior_audit)]},
        'arithmetic_accuracy_or_quality_waiver': False}
    for path, digest in closure.items():
        require(sha(path) == digest and sha(job / 'sources' / digest) == digest, 'Current and executed source: ' + path)
    command = [s.replace('{output}', str(job / 'worker')) for s in mf['command']]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 120
            and receipt['command'] == launch['command'] == command
            and receipt['label'] == mf['label'] == label and receipt['gpus'] == launch['gpus'] == [1], 'Actual bounded CLOSED0 GPU1 command and receipt')
    startup = read(job / 'worker/pre-framework-startup.json')
    require(startup['framework_imports'] == startup['GPU_calls'] == 0 and startup['lease_FDs']
            and startup['source_sha256'] == plan['source_sha256'] and startup['plan_sha256'] == sha(ap), 'Actual pre-framework source-bound inherited lease capture')
    value = read(job / 'worker/operation.json')
    cleanup = read(job / 'worker/cleanup.json')
    reference = read(plan['retained_operation_reference'])
    require(value['status'] == 'TARGETED_HOT_CACHE_BYTES_LEDGER_AND_SHORT_ABBA_ASSESSED'
            and value['plan_sha256'] == sha(ap), 'Actual operation result bound to admitted plan')
    proof = value['proof']
    require(proof['proof_keys'] == 26 and proof['actual_witnesses'] == reference['results']['control']['hashes']
            and reference['status'] == 'REPRESENTATIVE_BYTES_AND_NATIVE_VJP_EXACT', 'All26 actual native Y and prepared-operand hashes match retained reference')
    intervals = value['ABBA']
    require([row['arm'] for row in intervals] == ['control', 'candidate', 'candidate', 'control'], 'Actual matched ABBA interval order')
    for row in [proof, *intervals]:
        s = row['stats']
        require(s['methods_restored'] is True and s['explicit_update_clears'] == 1, 'Actual scope methods and complete update clear')
        if row['arm'] == 'candidate':
            require(s['actual_preparation_misses'] == 8 and s['cross_layer_hits'] == 4
                    and s['logical_H2D_input_bytes'] == 575963136 and s['maximum_held_bytes'] == 575963136
                    and s['maximum_union_packed_bytes'] == 575963136
                    and s['maximum_extra_vs_current_layer_bytes'] == 269402112
                    and s['hot_byte_cap'] == 575963136 and s['held_empty'] is True and s['versions_unchanged'] is True,
                    'Actual candidate8-miss,4-cross-hit,575963136-resident,269402112-extra immutable ledger')
        else:
            require(s['retention_enabled'] is True and s['actual_GPU_cache_misses'] == 12
                    and s['logical_H2D_input_bytes'] == 845365248 and s['maximum_live_packed_bytes'] <= 306561024,
                    'Actual selected one-layer control12-miss bounded ledger')
    means = {arm: sum(row['seconds'] for row in intervals if row['arm'] == arm) / 2 for arm in ('control', 'candidate')}
    ratio = means['candidate'] / means['control']
    require(means == value['mean_lifecycle_seconds'] and ratio == value['candidate_control_ratio']
            and value['slow_stop'] is (ratio >= 1.2), 'Actual short lifecycle timing arithmetic and predeclared slower stop')
    resources = value['resources']
    require(resources['actual_UUID'].removeprefix('GPU-').lower() == plan['target']['UUID'].removeprefix('GPU-').lower()
            and len(resources['affinity']) == resources['threads'] == 1
            and 0 < resources['active_seconds'] <= 40 and resources['whole_worker_seconds'] <= 110
            and 0 < resources['peak_allocated_bytes'] <= resources['peak_reserved_bytes'] <= 3.5 * 2**30,
            'Actual GPU1 UUID,1CPU,40/110s and original3.5GiB allocator caps')
    require(cleanup == {'flags_restored': True, 'GPU_cache_empty': True, 'CPU_input_cache_empty': True,
                        'arithmetic_or_quality_failure_waiver': False}, 'Actual flags/caches restored without accuracy or quality waiver')
    require(value['native_backward_executions'] == 0 and value['native_gI_and_higher_precision_references_reused'] is True
            and value['training_quality_qualified'] is value['automatic_promotion'] is False,
            'Original native backward/references reused; no new arithmetic or quality promotion')
    report.update(status='HOT_NATIVE_CACHE_OPERATION_GATE_PASSED', GPU_admitted_plan={'path': str(ap), 'sha256': sources[str(ap)]},
                  GPU_manifest={'path': str(mp), 'sha256': sources[str(mp)]}, actual_job=str(job), receipt=receipt,
                  mean_lifecycle_seconds=means, candidate_control_ratio=ratio,
                  lifecycle_time_reduction_pct=100 * (1 - ratio), semantic_gate={'all26_native_Y_prepared_witnesses_exact': True,
                  'candidate_misses': 8, 'control_misses': 12, 'cross_layer_hits': 4,
                  'candidate_resident_bytes': 575963136, 'extra_packed_bytes': 269402112,
                  'saved_logical_H2D_bytes': 269402112, 'all_caps_cleanup_and_immutable_versions': True},
                  next_all6_decision='HOT7_SCREEN_MERITED' if ratio < 1 else 'HOLD_FOR_PERFORMANCE_CAUSE_REVIEW',
                  operation_resources=resources, numerical_or_training_quality_qualified=False, automatic_promotion=False)
except BaseException as e:
    report['failure'] = type(e).__name__ + ': ' + str(e)
rss = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024
assert rss <= 200 * 1024**2
report.update(source_sha256=sources, checks=checks,
              resources={'CPU': 47, 'threads': 1, 'AS_bytes': 1024**3, 'actual_VmHWM_bytes': rss,
                         'RSS_cap_bytes': 200 * 1024**2, 'seconds': time.monotonic() - start, 'framework_imports': 0, 'GPU_calls': 0},
              finished_utc=datetime.now(timezone.utc).isoformat())
path = HERE / (PREFIX + 'operation-strict-readout-result-v2.json')
with path.open('x') as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({'result': str(path), 'sha256': sha(path), 'status': report['status'],
                  'candidate_control_ratio': report.get('candidate_control_ratio'), 'resources': report['resources'],
                  'failure': report.get('failure')}))
if report['status'] != 'HOT_NATIVE_CACHE_OPERATION_GATE_PASSED':
    raise SystemExit(1)
