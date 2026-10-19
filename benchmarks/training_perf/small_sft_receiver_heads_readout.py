"""Close the retained receiver head-batch component without model extrapolation."""
import hashlib
import json
from pathlib import Path
import statistics

R = Path(__file__).resolve().parents[2]
O = R/'benchmarks/results/training_perf/small_sft70_20261016'
Q = R/'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20):digest.update(block)
    return digest.hexdigest()


if __name__=='__main__':
    label = 'small-sft70-receiver-heads-GPU-20261018-v1'
    job,launch,receipt = [read(Q/label/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and job['kind']=='performance'
    assert launch['source_sha256']==job['source_sha256'] and launch['job_sha256']==sha(Q/label/'job.json')
    for name,digest in job['source_sha256'].items():assert sha(Q/label/'sources'/digest)==digest,name
    output = O/'receiver-heads-GPU-v1'
    assert read(output/'result.json')['completed']
    rows = []
    for name,capture in [('dense',O/'global-attention'),('sparse',O/'sparse-global34-capture-v1/capture-global34')]:
        report = read(output/name/'result.json')
        assert report['passed'] and report['capture_sha256']==read(capture/'metadata.json')['sha256']
        assert report['GPU_UUID']==launch['uuids'][0] and report['capability']==[12,0]
        assert report['current']['group_heads']==1 and report['candidate']['group_heads']==4
        assert report['current']['score_source_sha256']==report['candidate']['score_source_sha256']
        for key in ('column_output','aligned_output'):assert report['current'][key] is report['candidate'][key] is False
        assert report['current']['compressible_memory'] and report['candidate']['compressible_memory']
        allocation,physical = report['allocator'],report['external_after_close']
        assert allocation['num_alloc_retries']==allocation['num_ooms']==0
        assert physical['live_bytes']==physical['live_allocations']==physical['cleanup_errors']==0
        assert physical['verified_compressed_allocations']==6
        assert allocation['reserved_bytes.all.peak']+physical['peak_bytes']<=12*2**30
        cases = report['cases'];assert set(cases)=={'control_before','receiver_head4','control_after'}
        for case in cases.values():
            for metric in ('event','wall'):
                values = case[metric+'_seconds']
                assert len(values)==7 and all(0<x<1 for x in values)
                assert statistics.median(values)==case['median_'+metric+'_seconds']
            assert set(case['native_differences'])=={'dQ','dK_per_head','dV_per_head'}
            for difference in case['native_differences'].values():
                assert difference['finite'] and 0<=difference['relative_L2']<=.02
                assert 0<=difference['max_error_over_reference_peak']<=.20
        savings = {}
        for metric in ('event','wall'):
            before,candidate,after = [cases[key]['median_'+metric+'_seconds'] for key in ('control_before','receiver_head4','control_after')]
            savings[metric] = dict(conservative_seconds=min(before,after)-candidate,
                conservative_fraction=1-candidate/min(before,after),control_drift_seconds=abs(before-after))
        rows.append(dict(capture=name,savings=savings,combined_peak_upper_bytes=allocation['reserved_bytes.all.peak']+physical['peak_bytes']))
    beneficial = all(row['savings'][metric]['conservative_seconds']>row['savings'][metric]['control_drift_seconds'] for row in rows for metric in ('event','wall'))
    report = dict(passed=True,rows=rows,source_archives_verified=len(job['source_sha256']),
        beneficial_on_both_captures=beneficial,promote_to_model=False,
        decision='Stop head4: dense regresses against both controls, despite a small sparse gain. No FP32 oracle, unaligned geometry, model, quality or sustained run is earned.',
        scope='Integrity and component timing only. Unchanged native-difference tolerances do not replace same-input FP32 gates. No cross-device critical-path or MFU extrapolation.',
        evidence_sha256={str(p):sha(p) for p in [Q/label/'receipt.json',output/'result.json',output/'dense/result.json',output/'sparse/result.json']})
    assert not beneficial
    (O/'receiver_heads_closed_v1.json').open('x').write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
