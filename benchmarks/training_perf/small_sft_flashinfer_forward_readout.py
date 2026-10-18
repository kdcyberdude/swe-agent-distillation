"""Close the exact retained private BF16 VO-split operation bracket; no reruns."""
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT/'benchmarks/results/training_perf/small_sft70_20261016'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft70-gluon-private BF16 VO-split-GPU-20261018-v1'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20):digest.update(block)
    return digest.hexdigest()


if __name__ == '__main__':
    receipt = json.loads((JOB/'receipt.json').read_text())
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    job = json.loads((JOB/'job.json').read_text())
    launch = json.loads((JOB/'launch.json').read_text())
    assert launch['job_sha256']==sha(JOB/'job.json') and launch['source_sha256']==job['source_sha256']
    for digest in job['source_sha256'].values():assert sha(JOB/'sources'/digest)==digest
    rows = []
    for device in (0,2):
        path = OUTPUT/f'gluon-private BF16 VO-split-GPU-v1/gpu{device}/result.json'
        report = json.loads(path.read_text())
        assert report['GPU_UUID']==launch['uuids'][device]
        assert report['capability']==([12,0] if device==0 else [8,9])
        cases = report['cases']
        assert set(cases)=={'control_before','flashinfer_fa2','control_after'}
        assert all(x['finite'] and not x.get('failed') for x in cases.values())
        candidate = cases['flashinfer_fa2']
        numerical = candidate['native_relative_L2']<=.01 and candidate['native_max_error_over_reference_peak']<=.10
        costs = {}
        for field in ('seconds','wall_seconds'):
            assert all(len(x[field])==7 and all(math.isfinite(v) and v>0 for v in x[field]) for x in cases.values())
            means = {k:statistics.mean(x[field]) for k,x in cases.items()}
            medians = {k:statistics.median(x[field]) for k,x in cases.items()}
            drift = max(abs(means['control_before']-means['control_after']),abs(medians['control_before']-medians['control_after']))
            mean_saving = min(means[k]-means['flashinfer_fa2'] for k in ('control_before','control_after'))
            median_saving = min(medians[k]-medians['flashinfer_fa2'] for k in ('control_before','control_after'))
            passed = (mean_saving>drift and median_saving>drift and 7*min(mean_saving,median_saving)>.03728946547
                and all(means['flashinfer_fa2']<.99*means[k] and medians['flashinfer_fa2']<.99*medians[k] for k in ('control_before','control_after')))
            costs[field] = dict(means=means,medians=medians,bracket_drift_seconds=drift,
                conservative_seven_call_mean_saving=7*mean_saving,cost_gate_passed=passed)
        rows.append(dict(device=device,native_screen_passed=numerical,native_byte_exact=candidate['native_byte_exact'],
            costs=costs,kernel_resources=next(r['resources'] for r in json.loads((OUTPUT/'flashinfer_single_VO_CPU_closed_v2.json').read_text())['rows'] if r['architecture']==('sm_120f' if device==0 else 'sm_89')),
            eligible_for_FP32_qualification=numerical and all(x['cost_gate_passed'] for x in costs.values()),
            report_sha256=sha(path)))
    result = dict(analysis_completed=True,source_archives_verified=len(job['source_sha256']),rows=rows,
        eligible_devices=[row['device'] for row in rows if row['eligible_for_FP32_qualification']],
        wall_seconds=receipt['wall_seconds'],scope='Full-length operation bracket only. Byte-identical native Y/LSE on retained input does not establish FP32 or training quality. Slower cases stop before model integration; compiler spill improvements do not establish speed or MFU.')
    (OUTPUT/'flashinfer_single_VO_GPU_closed_v1.json').open('x').write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
