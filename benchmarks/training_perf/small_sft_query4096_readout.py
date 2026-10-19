"""Close the four fixed query-chunk brackets; qualify neither model nor FP32."""
import json
import statistics

from small_sft_receiver_heads_readout import O,Q,read,sha


if __name__=='__main__':
    label = 'small-sft70-query4096-GPU-20261018-v1'
    job,launch,receipt = [read(Q/label/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and job['kind']=='performance'
    assert launch['source_sha256']==job['source_sha256'] and launch['job_sha256']==sha(Q/label/'job.json')
    for name,digest in job['source_sha256'].items():assert sha(Q/label/'sources'/digest)==digest,name
    output = O/'query4096-GPU-v1'
    assert read(output/'result.json')['completed']
    rows = []
    for device in (2,0):
        arch = 8 if device==2 else 12
        for name,capture in [('dense',O/'global-attention'),('sparse',O/'sparse-global34-capture-v1/capture-global34')]:
            directory = output/f'GPU{device}-{name}'
            report = read(directory/'result.json')
            assert report['passed'] and report['capture_sha256']==read(capture/'metadata.json')['sha256']
            assert report['GPU_UUID']==launch['uuids'][device] and report['capability'][0]==arch
            current,candidate = report['current'],report['candidate']
            assert current['group_heads']==(4 if arch==8 else 1) and candidate['group_heads']==(2 if arch==8 else 1)
            assert candidate['query_rows']==4096 and current['score_source_sha256']==candidate['score_source_sha256']
            for proof,filename in [(current,'current-vjp.py'),(candidate,'query4096-vjp.py')]:
                assert proof['compressible_memory'] and not proof['column_output'] and not proof['aligned_output']
                assert proof['pack_depth']==32 and sha(directory/filename)==proof['VJP_source_sha256']
            native = (directory/'current-vjp.py').read_text()
            changed = (directory/'query4096-vjp.py').read_text()
            assert native.replace('group_heads,2048,length','group_heads,4096,length').replace('range(0,length,2048)','range(0,length,4096)').replace('min(start+2048,length)','min(start+4096,length)')==changed
            allocation,physical = report['allocator'],report['external_after_close']
            assert allocation['num_alloc_retries']==allocation['num_ooms']==0
            assert physical['live_bytes']==physical['live_allocations']==physical['cleanup_errors']==0
            assert physical['verified_compressed_allocations']==6
            assert allocation['reserved_bytes.all.peak']+physical['peak_bytes']<=12*2**30
            cases = report['cases'];assert set(cases)=={'control_before','query4096','control_after'}
            for case in cases.values():
                assert set(case['native_differences'])=={'dQ','dK_per_head','dV_per_head'}
                for difference in case['native_differences'].values():
                    assert difference['finite'] and 0<=difference['relative_L2']<=.02
                    assert 0<=difference['max_error_over_reference_peak']<=.20
                for metric in ('event','wall'):
                    values = case[metric+'_seconds'];assert len(values)==7 and all(0<x<1 for x in values)
                    assert statistics.median(values)==case['median_'+metric+'_seconds']
            savings = {}
            for metric in ('event','wall'):
                before,value,after = [cases[k]['median_'+metric+'_seconds'] for k in ('control_before','query4096','control_after')]
                saved = min(before,after)-value
                savings[metric] = dict(conservative_seconds=saved,conservative_fraction=1-value/min(before,after),
                    control_drift_seconds=abs(before-after),material_beyond_drift=saved>abs(before-after) and value<.99*min(before,after))
            rows.append(dict(device=device,capture=name,savings=savings,combined_peak_upper_bytes=allocation['reserved_bytes.all.peak']+physical['peak_bytes']))
    eligible = [device for device in (2,0) if all(row['savings'][metric]['material_beyond_drift'] for row in rows if row['device']==device for metric in ('event','wall'))]
    result = dict(passed=True,rows=rows,source_archives_verified=len(job['source_sha256']),
        eligible_component_devices=eligible,promote_to_model=False,
        decision='Only architectures with >1percent event AND wall savings against both controls beyond drift on BOTH captures earn further FP32/geometry investigation. Other architectures retain control. Model admission still needs end-to-end benefit and original memory/numerical checks.',
        scope='Original native-difference and operation memory checks only; no independent FP32 oracle, unaligned-document, training quality, sustained MFU or whole-job qualification.',
        evidence_sha256={str(p):sha(p) for p in [Q/label/'receipt.json',output/'result.json']+[output/f'GPU{d}-{n}/result.json' for d in (2,0) for n in ('dense','sparse')]})
    (O/'query4096_closed_v1.json').open('x').write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
