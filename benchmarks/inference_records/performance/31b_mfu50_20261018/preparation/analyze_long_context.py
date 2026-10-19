"""CPU evidence for original near-32K cases and a conditional PP partition."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent
PERF=ROOT/'benchmarks/training_perf';sys.path.insert(0,str(PERF))
from inference_adk_flops import request_flops


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def partition(costs,fixed,total):
    """Exact minimax positive-integer partition for the declared linear cost model."""
    dp={(0,0):(0.,[])};stages=len(costs)
    for stage in range(stages):
        for used in range(stage+1,total-(stages-stage-1)+1):
            candidates=[]
            for count in range(1,used+1):
                previous=dp.get((stage,used-count))
                if previous is not None:
                    candidates.append((max(previous[0],costs[stage]*count+fixed[stage]),previous[1]+[count]))
            if candidates:dp[stage+1,used]=min(candidates)
    return dp[stages,total]


def analyze():
    spec_path=HERE/'request_pipeline_natural_canary_spec_v1.json';spec=json.loads(spec_path.read_text())
    request_path=Path(spec['reference_requests']);ref=spec['b1_reference']
    paths=[Path(ref[k]) for k in ('manifest','outputs','grades')]+[request_path]
    expected={**ref['sha256'],**spec['reference_sha256']}
    if any(sha(path)!=expected[str(path)] for path in paths):raise ValueError('Original reference changed')
    requests=[json.loads(line) for line in request_path.read_text().splitlines()]
    outputs={(r['dataset'],r['index']):r for r in map(json.loads,Path(ref['outputs']).read_text().splitlines())}
    grades={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,Path(ref['grades']).read_text().splitlines())}
    ledger_path=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/ten_minute/readout10_31b_qualified_native_v1.json'
    ledger=json.loads(ledger_path.read_text())['model_matrix_ledger'];cases=[]
    for row in requests:
        if row['dataset']!='retrieval' or row['index'] not in range(12,18):continue
        key=(row['dataset'],row['index']);old=outputs[key];prompt=len(row['prompt_token_ids']);generated=len(old['token_ids'])
        if not grades[key] or prompt!=31489 or generated!=11 or old['finish_reason']!='stop':
            raise ValueError('Original six near-32K cases changed')
        cases.append(dict(dataset=key[0],index=key[1],prompt_tokens=prompt,
            generated_tokens=generated,natural_cap=128,finish_reason=old['finish_reason'],native_passed=True,
            prompt_sha256=hashlib.sha256(json.dumps(row['prompt_token_ids'],separators=(',',':')).encode()).hexdigest(),
            original_token_ids_sha256=hashlib.sha256(json.dumps(old['token_ids'],separators=(',',':')).encode()).hexdigest(),
            useful_work=request_flops(ledger,prompt,0,generated)))
    cases.sort(key=lambda r:r['index']);assert len(cases)==6
    work=sum(r['useful_work']['total'] for r in cases);peak=1124.1e12;wall=work/(.5*peak)
    profile_path=HERE/'qualified_pp6_profile_closed_audit_v2.json'
    trace=json.loads(profile_path.read_text())
    traces=sorted((r for r in trace['traces'] if r.get('CUDA_events')),key=lambda r:r['rank'])
    if [r['rank'] for r in traces]!=list(range(6)):raise ValueError('Require every native PP6 rank')
    fixed=[r['category_union_seconds'].get('dense_GEMM_GEMV',0.) for r in traces]
    costs=[(r['non_NCCL_activity_union_seconds']-f)/10 for r,f in zip(traces,fixed)]
    bottleneck,counts=partition(costs,fixed,60)
    predicted=[c*n+f for c,n,f in zip(costs,counts,fixed)]
    result=dict(completed_CPU_analysis=True,promoted=False,GPU_jobs_admitted=0,
        original_near32K_cases=cases,actual_prompt_occupancy_fraction=31489/32768,
        scope='Original long-context retrieval cohort, distinct from native SWE actor histories and from useful full32768-token occupancy. No new request padding, altered natural stopping or replacement corpus.',
        fixed_original_six_case_work_FLOPs=work,reference_peak_TFLOPs=peak/1e12,
        strict50pct_requires_fixed_work_wall_seconds_less_than=wall,
        corresponding_uncached_prefill_tokens_per_full_wall_second_greater_than=sum(r['prompt_tokens'] for r in cases)/wall,
        corresponding_completed_output_tokens_per_full_wall_second_greater_than=sum(r['generated_tokens'] for r in cases)/wall,
        conditional_partition=dict(native_counts=[10]*6,candidate_counts=counts,
            native_non_NCCL_trace_costs_seconds=[r['non_NCCL_activity_union_seconds'] for r in traces],
            per_layer_trace_costs_seconds=costs,fixed_head_trace_costs_seconds=fixed,
            candidate_linear_model_costs_seconds=predicted,
            conditional_bottleneck_speedup=max(r['non_NCCL_activity_union_seconds'] for r in traces)/bottleneck,
            caveats='Linear cost assumption from six model steps of one partial instrumented4K profile. Not measured candidate throughput, a32K profile or a physical upper bound. Ignores changed full/sliding mix, memory/KV capacity, communication, compiler behavior and architecture-dependent arithmetic. Trace run failed cross-engine logprob gate and profiler restart; cannot qualify a serving policy.'),
        next_decision='After storage recovery and source/input/model/queue reconciliation: first close pending native batch-geometry diagnostic. Then use these unchanged six near-32K originals in a same-engine native/isolated/native natural128-cap screen with original output/cache/preemption gates. No full-quality or sustained target is substituted by this screen. Consider declared12/12/8/8/8/12 partition only after kernel repeatability and memory admission are resolved.',
        full_quality_qualified=False,sustained_useful32K_50pct_qualified=False,
        source_sha256={str(p):sha(p) for p in paths+[spec_path,ledger_path,profile_path,PERF/'inference_adk_flops.py',Path(__file__).resolve()]})
    destination=HERE/'original_long_context_and_partition_v1.json';destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('original_near32K_cases','source_sha256')},indent=2))
    return result


if __name__=='__main__':analyze()
