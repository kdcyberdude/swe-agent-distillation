"""Close row-activity full-VJP cost without assigning model or MFU credit."""
import hashlib
import json
from pathlib import Path
import statistics

from gpu_queue import UUIDS


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[2]
    output = root/'benchmarks/results/training_perf/small_sft70_20261016'
    label = 'small-sft70-score-activity-screen-20261017-v1'
    job_dir = root/'benchmarks/results/training_perf/gpu_queue/jobs'/label
    job,receipt = [read(job_dir/name) for name in ('job.json','receipt.json')]
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
    for name,digest in job['source_sha256'].items():
        assert sha(Path(name)) == sha(job_dir/'sources'/digest) == digest,name
    folder = output/'score-activity-screen-v1'
    assert read(folder/'result.json')['passed']
    devices = {}
    for device in (0,2):
        report = read(folder/f'gpu{device}/result.json')
        assert report['GPU_UUID'] == UUIDS[device]
        assert report['candidate']['activity_prepass']
        assert report['candidate']['group_heads'] == report['current']['group_heads'] == (1 if device == 0 else 4)
        assert report['global_registry_unchanged'] and report['independent_implementations']
        rows = report['cases']
        assert set(rows) == {'control_before','activity','control_after'}
        for row in rows.values():
            assert set(row['native_differences']) == {'dQ','dK_per_head','dV_per_head'}
            for difference in row['native_differences'].values():
                assert difference['finite'] and difference['relative_L2'] <= .02
                assert difference['max_error_over_reference_peak'] <= .20
        allocator = report['allocator']
        assert allocator['num_alloc_retries'] == allocator['num_ooms'] == 0
        assert max(allocator[k] for k in ('allocated_bytes.all.peak','reserved_bytes.all.peak')) <= 12*2**30
        costs = {}
        for clock in ('event','wall'):
            samples = {name:row[clock+'_seconds'] for name,row in rows.items()}
            assert all(len(values) == 7 and all(t > 0 for t in values) for values in samples.values())
            means = {name:statistics.mean(values) for name,values in samples.items()}
            medians = {name:statistics.median(values) for name,values in samples.items()}
            controls = ('control_before','control_after')
            reductions = {name:1-means['activity']/means[name] for name in controls}
            median_reductions = {name:1-medians['activity']/medians[name] for name in controls}
            drift = abs(means['control_after']/means['control_before']-1)
            median_drift = abs(medians['control_after']/medians['control_before']-1)
            saving = 7*(min(means[name] for name in controls)-means['activity'])
            passed = (min(reductions.values()) > max(.01,drift)
                      and min(median_reductions.values()) > max(.01,median_drift)
                      and saving > .01*3.7289465473319674)
            costs[clock] = dict(means=means,medians=medians,reductions=reductions,
                median_reductions=median_reductions,control_drift=drift,median_control_drift=median_drift,
                optimistic_seven_call_saving_seconds=saving,cost_pass=passed)
        devices[str(device)] = dict(costs=costs,eligible_for_FP32_qualification=all(c['cost_pass'] for c in costs.values()),report=report)
    result = dict(integrity_passed=True,devices=devices,
        eligible_devices=[int(d) for d,row in devices.items() if row['eligible_for_FP32_qualification']],
        scope='Full current-size VJP component only, all seven event/wall samples. Original native-difference caps and resources, both clocks mean/median >1percent against both controls beyond drift and optimistic7-call saving >1percent full update. Original FP32 Y/dQ/dK/dV still required before model, quality or sustained MFU.',
        wall_seconds=receipt['wall_seconds'],source_archives_verified=len(job['source_sha256']),
        evidence_sha256={str(p):sha(p) for p in folder.rglob('*') if p.is_file()})
    with (output/'score_activity_screen_closed_v1.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('devices','evidence_sha256')}))
    print(json.dumps({d:row['costs'] for d,row in devices.items()}))


if __name__ == '__main__':
    main()
