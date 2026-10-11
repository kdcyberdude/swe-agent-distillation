"""Read one closed candidate-only native-delta screen; never polls or qualifies."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-direct-delta-'
LABEL='baseline32k-large-attention-fused-direct-delta1924-AD102-v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL


def compact(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>2**20:raise ValueError('Closed compact metadata only')
    raw=path.read_bytes()
    return json.loads(raw),dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest())


def run(destination):
    receipt,receipt_ref=compact(JOB/'receipt.json')
    if receipt['label']!=LABEL or not receipt['finished_utc']:raise ValueError('Actual closed receipt required; no polling')
    job,job_ref=compact(JOB/'job.json');launch,launch_ref=compact(JOB/'launch.json')
    output=JOB/'worker'
    if (receipt['command']!=launch['command'] or
        receipt['command']!=[s.replace('{output}',str(output)) for s in job['command']] or
        launch['job_sha256']!=job_ref['sha256'] or launch['source_sha256']!=job['source_sha256']):
        raise ValueError('Exact source-pinned current job/command identity')
    plan,plan_ref=compact(HERE/(PREFIX+'admitted-v1.json'))
    if job['source_sha256'].get(plan_ref['path'])!=plan_ref['sha256']:raise ValueError('Actual source-pinned packet')
    result=dict(closed=True,actual_queue_exit_code=receipt['exit_code'],queue_receipt=receipt_ref,
        actual_job=job_ref,actual_launch=launch_ref,actual_packet=plan_ref,finished_UTC=receipt['finished_utc'],
        actual_job_wall_seconds=receipt['wall_seconds'],root_attempt=plan['root_admission']['attempt_id'],
        reserved_gpus=list(range(6)),active_GPU=2,native_VJP_baseline=plan['native_VJP_baseline'],
        candidate_native_delta_complete=False,numerical_qualified=False,timing_qualified=False,
        pilot_quality_qualified=False,broader_quality_qualified=False,useful_MFU=None,energy=None,
        scope='Historical1924 candidate-only direct gradient delta. Native outputs are a retained control, not an ideal oracle; shared native outliers remain unknown for full-model quality.')
    if (output/'summary.json').is_file():
        row,evidence=compact(output/'summary.json');result.update(controller_summary=evidence,
            controller_passed=row['passed'],controller_error=row.get('error'))
    if (output/'worker.result.json').is_file():
        row,evidence=compact(output/'worker.result.json')
        if row['root_attempt']!=result['root_attempt'] or row['fixture_manifest']!=plan['fixture_manifest']:
            raise ValueError('Same actual worker/input/attempt')
        result.update(worker_result=evidence,worker_passed=row['passed'],worker_error=row.get('error'),
            cleanup_error=row.get('cleanup_error'),worker_completed=row.get('candidate_native_delta_complete'),
            worker_diagnostic_screen_pass=row.get('diagnostic_screen_pass'))
    path=output/'global1924.result.json'
    if path.is_file():
        row,evidence=compact(path)
        expected={k:plan['native_VJP_baseline'][k] for k in ('readout','manifest','payload')}
        if (row['contract']!=plan['direct_delta_contract'] or row['native_baseline_witness']!=expected or
            row['policy']!=plan['policy'] or row['limits']!=plan['cost'] or
            row['fixture_receipt']['metadata']!=plan['fixture_metadata'] or
            row['native_VJP_recomputed'] is not False or row['FP32_reference_recomputed'] is not False):
            raise ValueError('Actual unchanged candidate-only operation and retained native witness')
        result.update(operation_result=evidence,candidate_native_delta_complete=row['status']=='candidate_native_delta_complete',
            comparisons=row['comparisons'],gQ_witness_rows=row['gQ_witness_rows'],
            candidate_native_delta_within_original_diagnostic_bounds=row['candidate_native_delta_within_original_diagnostic_bounds'],
            candidate_ledger=row['candidate_ledger'],kv_fusion_ledger=row['kv_fusion_ledger'],
            peak_reserved_bytes=row['peak_reserved_bytes'],
            diagnostic_candidate_JIT_and_VJP_host_seconds=row['diagnostic_candidate_JIT_and_VJP_host_seconds'],
            steadystate_VJP_seconds=None,VJP_speedup=None)
    if not destination.is_absolute() or destination.parent!=HERE:raise ValueError('New local compact result only')
    with destination.open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    print(json.dumps(dict(path=str(destination),exit_code=result['actual_queue_exit_code'],
        candidate_native_delta_complete=result['candidate_native_delta_complete'],numerical_qualified=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
    else:run(args.output)
