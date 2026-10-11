"""Read one closed historical whole-attention screen without loading operands."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-fused-op-'
LABEL = PREFIX + 'integration1924-AD102-v1'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL


def ref(path):
    if not path.is_absolute() or not path.is_file() or path.stat().st_size > 2**20:
        raise ValueError('Closed compact metadata only')
    raw = path.read_bytes()
    if len(raw) > 2**20:
        raise ValueError('Bounded compact read')
    return json.loads(raw), dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def run(destination):
    receipt, receipt_ref = ref(JOB/'receipt.json')
    if receipt['label'] != LABEL or not receipt['finished_utc']:
        raise ValueError('Actual closed outer receipt required; no polling')
    job, job_ref = ref(JOB/'job.json')
    launch, launch_ref = ref(JOB/'launch.json')
    output = JOB/'worker'
    if (receipt['command'] != launch['command'] or receipt['command'] !=
            [s.replace('{output}', str(output)) for s in job['command']] or
            launch['job_sha256'] != job_ref['sha256'] or
            launch['source_sha256'] != job['source_sha256']):
        raise ValueError('Actual queued command and source identity')
    plan, plan_ref = ref(HERE/(PREFIX+'integration-admitted-v1.json'))
    if job['source_sha256'].get(plan_ref['path']) != plan_ref['sha256']:
        raise ValueError('Actual protected admission identity')
    result = dict(schema='baseline32k_large_attention_closed_integration_readout_v1',
        closed=True, actual_queue_exit_code=receipt['exit_code'], queue_receipt=receipt_ref,
        finished_UTC=receipt['finished_utc'], wall_seconds=receipt['wall_seconds'],
        actual_job=job_ref, actual_launch=launch_ref, actual_admitted_packet=plan_ref,
        root_attempt=plan['root_admission']['attempt_id'], cohort=plan['cohort'],
        reserved_gpus=plan['reserved_gpus'], active_compute_physical_gpu=2,
        GPU_UUID=plan['GPU_UUIDs'][2], fixture_manifest=plan['fixture_manifest'],
        retained_FP32_reference=plan['retained_FP32_reference'],
        old_FP32_reference_failure=plan['old_FP32_reference_failure'], policy=plan['policy'],
        operation_result=None, operation_diagnostic_screen_pass=None,
        numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
        current32K_performance_qualified=False, training_speedup=None, useful_MFU=None,
        FP32_oracle_error_certified=False)
    if (output/'summary.json').is_file():
        summary, evidence = ref(output/'summary.json')
        result.update(controller_summary=evidence, controller_passed=summary['passed'],
            controller_error=summary.get('error'), actual_worker_exit_code=summary['worker_exit_code'])
    if (output/'worker.result.json').is_file():
        worker, evidence = ref(output/'worker.result.json')
        if (worker['root_attempt'] != result['root_attempt'] or
                worker['GPU_UUID'] != result['GPU_UUID'] or
                worker['fixture_manifest'] != result['fixture_manifest']):
            raise ValueError('Actual worker attempt and fixture join')
        result.update(worker_result=evidence, worker_passed=worker['passed'],
            worker_error=worker.get('error'), cleanup_error=worker.get('cleanup_error'))
    path = output/'global1924.result.json'
    if path.is_file():
        value, evidence = ref(path)
        fixture = value['fixture_receipt']
        if (fixture['metadata'] != plan['fixture_metadata'] or
                fixture['fixture_manifest'] != plan['fixture_manifest'] or
                fixture['retained_FP32_reference'] != plan['retained_FP32_reference'] or
                fixture['old_FP32_reference_failure'] != plan['old_FP32_reference_failure'] or
                value['policy'] != plan['policy']):
            raise ValueError('Identical represented inputs, reference and predeclared policy')
        comparisons, timing = value['comparisons'], value['phase_times']
        diagnostic = all(comparisons[n][s]['diagnostic_screen_pass']
            for n in ('Y','gQ','gK','gV') for s in ('native_to_FP32','candidate_to_FP32'))
        result.update(operation_result=evidence, status=value['status'],
            operation_diagnostic_screen_pass=diagnostic, comparisons=comparisons,
            first_local_failure=value['first_local_failure'],
            first_gradient_failure=value['first_gradient_failure'],
            unchanged_FW_dQ_exact=value['unchanged_FW_dQ_exact'], phase_times=timing,
            VJP_speedup_provisional=value['VJP_speedup_provisional'],
            peak_reserved_bytes=value['peak_reserved_bytes'], scope=value['scope'])
        for phase in ('FW','VJP'):
            n, c = timing.get('native_timed_'+phase, []), timing.get('candidate_timed_'+phase, [])
            if len(n) != len(c):
                raise ValueError('Actual paired repetitions')
            if n:
                result[phase+'_timing'] = dict(pairs=len(n),
                    native_median_host_seconds=statistics.median(r['host_seconds'] for r in n),
                    candidate_median_host_seconds=statistics.median(r['host_seconds'] for r in c))
    result['next_decision'] = ('Retain the separate1924 operation evidence; only a strict paired pass permits a bounded current32K integration screen.'
        if receipt['exit_code'] == 0 and result.get('controller_passed') is True and
        result.get('worker_passed') is True and result['operation_diagnostic_screen_pass'] is True
        else 'Keep whole-model integration held; investigate the first actual local/gradient failure or startup error using retained evidence.')
    if not destination.is_absolute() or destination.parent != HERE:
        raise ValueError('New local compact readout only')
    with destination.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(path=str(destination), exit_code=receipt['exit_code'],
        status=result.get('status'), operation_diagnostic_screen_pass=result['operation_diagnostic_screen_pass'],
        first_gradient_failure={s: (v and v['component']) for s,v in result.get('first_gradient_failure', {}).items()})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is None:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"fixture_payload_reads":0}')
    else:
        run(args.output)
