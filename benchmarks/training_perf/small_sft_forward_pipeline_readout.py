"""Close the two retained full-length forward screens under a CPU lease."""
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
    label = 'small-sft70-forward-inner-pipeline-screen-20261017-v1'
    job_dir = root/'benchmarks/results/training_perf/gpu_queue/jobs'/label
    job, receipt = [read(job_dir/name) for name in ('job.json','receipt.json')]
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
    assert not receipt['timed_out']
    for name, digest in job['source_sha256'].items():
        assert sha(Path(name)) == sha(job_dir/'sources'/digest) == digest, name
    folder = output/'forward-inner-pipeline-screen-v1'
    controller = read(folder/'result.json')
    assert controller['passed'] and len(controller['rows']) == 2
    cases = {}
    for device in (0,2):
        report = read(folder/f'gpu{device}/result.json')
        assert report['GPU_UUID'] == UUIDS[device]
        assert report['capability'] == ([12,0] if device == 0 else [8,9])
        assert set(report['cases']) == {'control_before','inner2','control_after'}
        assert report['peak_allocated_bytes'] <= 12*2**30
        rows = report['cases']
        for row in rows.values():
            assert not row.get('failed') and row['finite']
            assert len(row['seconds']) == 5 and all(t > 0 for t in row['seconds'])
        native_bytes = all(all(row['native_byte_exact'].values()) for row in rows.values())
        means = {name:statistics.mean(row['seconds']) for name,row in rows.items()}
        medians = {name:statistics.median(row['seconds']) for name,row in rows.items()}
        reductions = {name:1-means['inner2']/means[name] for name in ('control_before','control_after')}
        median_reductions = {name:1-medians['inner2']/medians[name] for name in reductions}
        mean_drift = abs(means['control_after']/means['control_before']-1)
        median_drift = abs(medians['control_after']/medians['control_before']-1)
        optimistic_saving = 7*(min(means['control_before'],means['control_after'])-means['inner2'])
        cost_pass = (min(reductions.values()) > max(.01,mean_drift)
                     and min(median_reductions.values()) > max(.01,median_drift)
                     and optimistic_saving > .01*3.7289465473319674)
        cases[str(device)] = dict(native_byte_exact=native_bytes,means=means,medians=medians,
            reductions=reductions,median_reductions=median_reductions,
            mean_control_drift=mean_drift,median_control_drift=median_drift,
            optimistic_seven_call_saving_seconds=optimistic_saving,cost_pass=cost_pass,
            eligible_for_FP32_qualification=native_bytes and cost_pass,report=report)
    size = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
    assert size < 2**30
    result = dict(integrity_passed=True,label=label,wall_seconds=receipt['wall_seconds'],
        source_archives_verified=len(job['source_sha256']),output_bytes=size,devices=cases,
        eligible_devices=[int(d) for d,c in cases.items() if c['eligible_for_FP32_qualification']],
        scope='Original retained full32K forward only. Five samples each of control/candidate/control. Requires native Y/LSE bytes and >1percent mean/median gain against both controls beyond drift, plus optimistic seven-call saving >1percent full update, before original FP32 Y/dQ/dK/dV qualification. No model, quality, sustained or MFU claim.',
        evidence_sha256={str(p):sha(p) for p in folder.rglob('*') if p.is_file()})
    with (output/'forward_inner_pipeline_screen_closed_v1.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('integrity_passed','wall_seconds','eligible_devices','output_bytes')}))
    for device,row in cases.items():
        print(json.dumps(dict(device=device,**{k:v for k,v in row.items() if k!='report'})))


if __name__ == '__main__':
    main()
