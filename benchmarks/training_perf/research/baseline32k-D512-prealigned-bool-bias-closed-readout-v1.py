"""Read retained, terminal bool-bias screens without GPU or queue mutations."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = HERE.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs'
CANDIDATE_SHA = 'abce70a95ac5322d5382bc48d9df96d6c1ca7ad23578c8e0b2c2904a2e542a5c'


def read(path):
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    assert (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns)
    return json.loads(raw), dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read_job(index, sm):
    job = JOBS/('baseline32k-D512-prealigned-bool-bias-GPU'+str(index)+'-v1')
    if not (job/'receipt.json').exists():
        return dict(job=str(job), status='NOT_CLOSED_YET')
    receipt, rr = read(job/'receipt.json')
    queued, qr = read(job/'job.json')
    launch, lr = read(job/'launch.json')
    assert receipt['gpus'] == queued['gpus'] == [index]
    assert launch['job_sha256'] == qr['sha256']
    assert launch['source_sha256'] == queued['source_sha256']
    admission_path = Path(queued['command'][4])
    admission, ar = read(admission_path)
    assert queued['source_sha256'][str(admission_path)] == ar['sha256']
    assert admission['queue_label'] == job.name and admission['expected_sm'] == sm
    assert all(queued['source_sha256'][p] == s for p, s in admission['source_sha256'].items())
    row = dict(job=str(job), status='CLOSED_QUEUE', queue=receipt, evidence=[rr, qr, lr, ar],
               qualified_operation=False, full_model_peak_reduction=None, useful_MFU=None)
    parent_path = job/'worker/controller.json'
    if not parent_path.exists():
        row['first_error'] = 'Missing controller receipt; cleanup remains unknown'
        return row
    parent, pr = read(parent_path)
    assert parent['closed'] is True
    row.update(controller=parent, evidence=row['evidence']+[pr])
    result_path = job/'worker/probe/result.json'
    if not result_path.exists():
        row.update(status='CLOSED_OPERATION_RESULT_MISSING', first_error=parent.get('error'),
                   retained_consumer_log=str(job/'worker/consumer.log'))
        return row
    result, tr = read(result_path)
    assert result['closed'] is True and result['source_sha256'] == CANDIDATE_SHA
    assert result['expected_UUID'] == admission['GPU_UUID']
    assert result['actual_SM'] == result['expected_SM'] == [int(x) for x in sm.split('.')]
    assert queued['source_sha256'][str(HERE/'baseline32k-D512-prealigned-bool-bias-candidate-v1.py')] == CANDIDATE_SHA
    peak = result['max_Torch_allocated_bytes']
    passed = bool(receipt['exit_code'] == 0 and parent['passed'] and parent.get('owned_consumer_removed')
                  and result['passed'] and result['reference_sanity']['passed'] and result['repeat']['passed']
                  and len(result['cases']) == 2 and all(c['passed'] for c in result['cases'])
                  and peak <= 2*2**30)
    memory = result.get('memory_screen')
    removed = None if not memory else (memory['native']['peak_added_Torch_bytes']
                                      - memory['candidate']['peak_added_Torch_bytes'])
    row.update(status='CLOSED_OPERATION_RESULT', evidence=row['evidence']+[tr], operation=result,
               qualified_operation=passed, first_error=result.get('error') or parent.get('error'),
               measured_constructor_peak_reduction_bytes=removed,
               allocation_scope='Source-equivalent where+pad control versus fused constructor; full SDPA/model peak unknown.')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [read_job(1, '12.0'), read_job(3, '8.9')]
    if any(r['status'] == 'NOT_CLOSED_YET' for r in rows):
        print(json.dumps(dict(closed=False, output_written=False, statuses=[r['status'] for r in rows])))
        raise SystemExit(2)
    assert not args.output.exists(), 'Append-only output already exists'
    report = dict(schema='baseline32k_D512_prealigned_bool_bias_closed_readout_v1',
                  created_UTC=datetime.now(timezone.utc).isoformat(), reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  CPU_only=True, jobs=rows, both_operations_qualified=all(r['qualified_operation'] for r in rows),
                  scope='Primitive forward/backward accuracy and constructor-only allocation screen. No full-model, quality or sustained performance promotion.')
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(closed=True, both_operations_qualified=report['both_operations_qualified'], output=str(args.output))))
