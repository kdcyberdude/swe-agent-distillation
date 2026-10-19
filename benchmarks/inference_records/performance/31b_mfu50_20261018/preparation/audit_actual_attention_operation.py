"""Audit the serving-layout operation screen; preserve its bounded scope."""
import json
from pathlib import Path
import runpy

from prepare_partition import ROOT,HERE,sha,save


def audit():
    reports = {}
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    for arch in ('sm120','sm89'):
        job = ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-actual-attention-{arch}-20261019-v2'
        receipt = json.loads((job/'receipt.json').read_text())
        manifest = json.loads((job/'job.json').read_text())
        result = json.loads((job/'worker/completion.json').read_text())
        for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
        checks = dict(exit0=receipt['exit_code'] == 0 and not receipt['timed_out'],
            ten_cases=len(result['cases']) == 10,
            FP64=all(e['passed'] for x in result['cases'] for m in x['errors'].values() for e in m.values()),
            paired=all(d['normalized_RMS_error'] <= .015625 for x in result['cases'] for d in x['candidate_to_native'].values()),
            q1_4_bytes=all(all(x['native_candidate_bytes_equal'].values()) for x in result['cases'] if not x['label'].endswith('q5')),
            actual_input_hash=result['capture_tensor_sha256'] == '451f2720c36f012ec29ec4a3178945ada91d27bda572149b0d8aa4088c62fec1',
            serving_KV_layout=result['serving_KV_view_strides'] == [131072,1024,32768,1],
            native_BF16_descale_views=result['native_BF16_KV_descale_views_supplied'],
            architecture=result['capability'] == ([12,0] if arch == 'sm120' else [8,9]))
        ratios = {x['label']:{mode:{state:med['native'][state]/med['segments16'][state] for state in med['native']}
            for mode,med in x['median_GPU_ms'].items()} for x in result['cases']}
        tail = next(x for x in result['cases'] if x['label'] == 'L31489_q5')
        reports[arch] = dict(checks=checks,qualified=all(checks.values()),ratios=ratios,
            near32k_median_GPU_ms=tail['median_GPU_ms'],near32k_FP64=tail['errors'],
            near32k_candidate_to_native=tail['candidate_to_native'],wall_seconds=receipt['wall_seconds'],
            evidence_sha256={str(p):sha(p) for p in (job/'receipt.json',job/'job.json',job/'worker/completion.json')})
        retain(job,HERE.parent/f'actual_attention_operation_{arch}_v2/queue')
    report = dict(actual_input_operation_screen_qualified=all(r['qualified'] for r in reports.values()),
        architectures=reports,source_sha256=sha(Path(__file__).resolve()),
        decision='Both actual31B serving-layout operation screens retain declared FP64/native gates. Native physicalB,H,N,2D KV is viewed with strides131072,1024,32768,1 and expanded BF16 K/V descale arguments passed unchanged under KVQuantMode.NONE. Previous contiguous-KV receipts and inactive model screen stay unqualified for serving. This permits only the corrected bounded model response/witness gate; no full quality or MFU promotion.',
        full_quality_qualified=False,model_response_numerics_qualified=False,MFU_qualified=False)
    save(HERE/'actual_attention_operation_closed_audit_v2.json',report)
    print(json.dumps(dict(qualified=report['actual_input_operation_screen_qualified'],
        results={a:dict(checks=r['checks'],near32k=r['near32k_median_GPU_ms'],ratios=r['ratios']['L31489_q5']) for a,r in reports.items()})))


if __name__ == '__main__': audit()
