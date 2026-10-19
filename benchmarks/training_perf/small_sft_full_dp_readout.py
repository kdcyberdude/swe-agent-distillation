"""Close the source full-dP cost screen against the declared weighted gate."""
import json
from pathlib import Path
import statistics

from small_sft_receiver_heads_readout import O,Q,read,sha


if __name__=='__main__':
    label = 'small-sft70-full-dP-sm89-GPU-20261019-v1'
    job,launch,receipt = [read(Q/label/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and job['kind']=='performance'
    assert launch['source_sha256']==job['source_sha256'] and launch['job_sha256']==sha(Q/label/'job.json')
    for name,digest in job['source_sha256'].items():assert sha(Q/label/'sources'/digest)==digest,name
    output = O/'full-dP-sm89-GPU-v1'
    assert read(output/'result.json')['completed']
    rows = []
    for name,capture in [('dense',O/'global-attention'),('sparse',O/'sparse-global34-capture-v1/capture-global34')]:
        report = read(output/name/'result.json')
        assert report['passed'] and report['capture_sha256']==read(capture/'metadata.json')['sha256']
        assert report['GPU_UUID']==launch['uuids'][2] and report['capability']==[8,9]
        assert report['current']['group_heads']==report['candidate']['group_heads']==4
        assert report['candidate']['full_dp_cublas'] and report['candidate']['full_dp_FP32']
        assert report['candidate']['DP_workspace_rows']==2048
        for key in ('column_output','aligned_output'):assert report['current'][key] is report['candidate'][key] is False
        assert report['current']['compressible_memory'] and report['candidate']['compressible_memory']
        allocation,physical = report['allocator'],report['external_after_close']
        assert allocation['num_alloc_retries']==allocation['num_ooms']==0
        assert physical['live_bytes']==physical['live_allocations']==physical['cleanup_errors']==0
        assert physical['verified_compressed_allocations']==6
        assert allocation['reserved_bytes.all.peak']+physical['peak_bytes']<=12*2**30
        cases = report['cases'];assert set(cases)=={'control_before','full_dp','control_after'}
        for case in cases.values():
            for metric in ('event','wall'):
                values = case[metric+'_seconds']
                assert len(values)==7 and all(0<x<1 for x in values)
                assert statistics.median(values)==case['median_'+metric+'_seconds']
            assert set(case['native_differences'])=={'dQ','dK_per_head','dV_per_head'}
            for difference in case['native_differences'].values():
                assert difference['finite'] and 0<=difference['relative_L2']<=.02
                assert 0<=difference['max_error_over_reference_peak']<=.20
        costs = {}
        for metric in ('event','wall'):
            for stat,reduce in [('mean',statistics.mean),('median',statistics.median)]:
                costs[metric+'_'+stat] = {key:reduce(cases[key][metric+'_seconds']) for key in cases}
        rows.append(dict(capture=name,weight=2 if name=='dense' else 5,costs=costs,
            native_differences=cases['full_dp']['native_differences'],
            combined_peak_upper_bytes=allocation['reserved_bytes.all.peak']+physical['peak_bytes']))
    weighted = {}
    for metric in rows[0]['costs']:
        before = sum(row['weight']*min(row['costs'][metric][key] for key in ('control_before','control_after')) for row in rows)
        candidate = sum(row['weight']*row['costs'][metric]['full_dp'] for row in rows)
        drift = sum(row['weight']*abs(row['costs'][metric]['control_before']-row['costs'][metric]['control_after']) for row in rows)
        saving = before-candidate
        weighted[metric] = dict(conservative_control_seconds=before,candidate_seconds=candidate,
            saving_seconds=saving,drift_seconds=drift,passed=saving>max(.037289,drift,.01*before))
    eligible = all(value['passed'] for value in weighted.values())
    result = dict(integrity_passed=True,rows=rows,weighted=weighted,eligible_for_FP32=eligible,
        promote_to_model=False,source_archives_verified=len(job['source_sha256']),
        decision=('Cost gate passed. Require original full32K FP32 operation gates, then a separate original23/30GiB production storage proof before any model timing.' if eligible else
                  'Stop full-dP cuBLAS: weighted complete-VJP saving misses the declared materiality/drift gate. No SM120, FP32, production-memory or model run earned.'),
        scope='Two retained source-SM89 complete VJPs only, weighted2dense+5sparse component cost estimate. All seven samples retained. No additive critical-path saving, throughput, quality or MFU claim.',
        evidence_sha256={str(p):sha(p) for p in [Q/label/'receipt.json',output/'result.json',output/'dense/result.json',output/'sparse/result.json']})
    (O/'full_dp_sm89_closed_v1.json').open('x').write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(integrity_passed=True,weighted=weighted,eligible_for_FP32=eligible,decision=result['decision'])))
