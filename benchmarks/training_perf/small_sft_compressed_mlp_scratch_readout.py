"""Close the retained full-product compressed MLP VJP operation bracket."""
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT/'benchmarks/results/training_perf/small_sft70_20261016'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft70-compressed-MLP-scratch-GPU-20261018-v1'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20):digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':
    job = json.loads((JOB/'job.json').read_text())
    launch = json.loads((JOB/'launch.json').read_text())
    receipt = json.loads((JOB/'receipt.json').read_text())
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert launch['job_sha256']==sha(JOB/'job.json') and launch['source_sha256']==job['source_sha256']
    for digest in job['source_sha256'].values():assert sha(JOB/'sources'/digest)==digest
    rows = []
    for device,length in ((0,32212),(2,19924)):
        path = OUTPUT/f'compressed-MLP-scratch-GPU-v1/gpu{device}/result.json'
        report = json.loads(path.read_text())
        assert report['GPU_UUID']==launch['uuids'][device] and report['rows']==length
        assert report['policy']['gradient_relative_L2_max']==.02 and report['policy']['gradient_max_error_over_reference_peak']==.20
        cases = report['cases'];assert set(cases)=={'control_before','compressed','control_after'}
        for label,row in cases.items():
            check = row['comparison']
            assert check['finite'] and check['passed']
            if check['relative_L2'] is None:assert check['maximum_absolute_error']==check['reference_RMS']==0
            else:assert check['relative_L2']<=.02 and check['max_error_over_reference_peak']<=.20
            assert row['full_VJP_rows']==dict(dX_gate=length,dX_up=length,dMiddle=length)
            clean = row['allocator_after_close']
            assert clean['live_bytes']==clean['live_allocations']==clean['cleanup_errors']==0
            peak = row['compressed_allocator']['peak_bytes'] if label=='compressed' else 0
            assert max(row['torch_allocated_peak'],row['torch_reserved_peak'])+peak<=12*2**30
        assert cases['compressed']['compressed_allocator']['verified_compressed_allocations']==5
        costs = {}
        for field in ('event_seconds','wall_seconds'):
            assert all(len(row[field])==7 and all(math.isfinite(v) and v>0 for v in row[field]) for row in cases.values())
            means = {k:statistics.mean(row[field]) for k,row in cases.items()}
            medians = {k:statistics.median(row[field]) for k,row in cases.items()}
            drift = max(abs(means['control_before']-means['control_after']),abs(medians['control_before']-medians['control_after']))
            mean_saving = min(means[k]-means['compressed'] for k in ('control_before','control_after'))
            median_saving = min(medians[k]-medians['compressed'] for k in ('control_before','control_after'))
            eligible = (min(mean_saving,median_saving)>drift and 20*min(mean_saving,median_saving)>.03728946547
                and all(means['compressed']<.99*means[k] and medians['compressed']<.99*medians[k] for k in ('control_before','control_after')))
            costs[field] = dict(means=means,medians=medians,drift_seconds=drift,
                conservative_20_layer_mean_saving_seconds=20*mean_saving,
                conservative_20_layer_median_saving_seconds=20*median_saving,cost_gate_passed=eligible)
        rows.append(dict(device=device,rows=length,active_incoming_rows=report['active_incoming_rows'],costs=costs,
            eligible_for_actual_model=all(c['cost_gate_passed'] for c in costs.values()),report_sha256=sha(path)))
    result = dict(passed=True,rows=rows,eligible_for_actual_model=all(row['eligible_for_actual_model'] for row in rows),
        source_archives_verified=len(job['source_sha256']),wall_seconds=receipt['wall_seconds'],
        scope='Original represented-input FP32 dX and all three dense products qualified on retained prefix/full document. Twenty-layer component projection excludes communication and synchronization; no whole-model, training-quality, sustained or MFU qualification.')
    (OUTPUT/'compressed_MLP_scratch_operation_closed_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
