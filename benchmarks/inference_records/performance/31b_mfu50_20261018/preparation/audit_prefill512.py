"""Regrade and measure the closed original-placement512-token short screen."""
import json
from pathlib import Path
import runpy
import sys

from audit_partition import ROOT,HERE,collector_closure,frozen,peak,sha,work
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_31b_prefill_budget_screen import server_phase_rates
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware
from inference_quality import numeric_answer

PHASES={'native2048_before':2048,'native512':512,'native2048_after':2048}


def evaluate(run,spec):
    folder=run/'prefill512_screen';summary=json.loads((folder/'result.json').read_text())
    def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
    for path,digest in spec['long_context_sources_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original useful input changed')
    requests,responses=rows(folder/'requests.jsonl'),rows(folder/'responses.jsonl');identity=lambda r:(r['phase'],r['warmup'],r['index'])
    expected=[(p,w,i) for p in PHASES for w,i in [(True,12)]+[(False,i) for i in range(12,18)]]
    if not 1<=len(requests)<=21 or len(responses)!=len(requests) or list(map(identity,requests))!=expected[:len(requests)] or list(map(identity,responses))!=expected[:len(responses)]:raise ValueError('Changed or incomplete original call prefix')
    inputs={r['index']:r['prompt_token_ids'] for r in rows(Path(spec['reference_requests'])) if r['dataset']=='retrieval'}
    label=next(r for r in spec['datasets'] if r['name']=='retrieval')
    if sha(Path(label['path']))!=label['sha256']:raise ValueError('Public labels changed')
    answers=[numeric_answer(r['answer']) for r in rows(Path(label['path']))];replies={identity(r):r for r in responses};public=[];frozen_failures=[]
    for number,(call,row) in enumerate(zip(requests,responses,strict=True),1):
        phase,warm,index=identity(call);reply=row['reply'];choice=reply['choices'][0];usage=reply['usage']
        payload=dict(model=spec['overrides']['model'],prompt=inputs[index],add_special_tokens=False,temperature=0.,seed=42,max_tokens=128,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
        if call['payload']!=payload or len(inputs[index])!=31489 or len(reply['choices'])!=1 or choice['index']!=0 or not 1<=len(choice['token_ids'])<=128 or choice['finish_reason']!='stop' or not frozen(row,row):raise ValueError('Changed natural original work/top5')
        if usage['prompt_tokens']!=31489 or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Changed useful work/cache')
        answer=numeric_answer(choice['text']);passed=answer is not None and answer==answers[index];public.append(passed)
        if not passed and number!=len(requests):raise ValueError('Continued after first public loss')
        if not warm and not frozen(replies['native2048_before',False,index],row):frozen_failures.append(phase)
    first_frozen=next(iter(frozen_failures),None)
    if first_frozen and (responses[-1]['phase']!=first_frozen or responses[-1]['warmup'] or responses[-1]['index']!=17):raise ValueError('Did not stop at failed phase boundary')
    passed=len(responses)==21 and all(public) and not frozen_failures
    if summary['short_quality_screen_passed']!=passed or (summary['failure'] is None)!=passed:raise ValueError('Controller quality gate differs')
    if not passed and all(public) and not frozen_failures:raise ValueError('Incomplete screen without independent stopping failure')
    if spec['pp_layer_partition']!=[10]*6 or summary['pp_layer_partition']!=[10]*6:raise ValueError('Original layer/GPU assignment changed')
    for name in ('placement_before','placement_after'):verify_placement(json.loads((folder/(name+'.json')).read_text())['results'],[10]*6)
    for path in folder.glob('*.metrics.json'):
        value=json.loads(path.read_text());parsed=parse_metrics(value['raw']);counters=[v for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{')]
        if parsed!=value['metrics'] or not counters or any(v!=0 for v in counters):raise ValueError('Changed raw/preemption metrics')
    steps=[r for r in rows(run/'request_pipeline_steps.jsonl') if r['total_tokens']];measurements={}
    for phase,budget in PHASES.items():
        if not any(r['phase']==phase for r in requests):continue
        actual=[r for r in steps if r['phase']==phase]
        if not actual or not any(r['total_tokens']==budget for r in actual) or any(r['isolated'] or r['token_budget']!=budget or r['total_tokens']>budget or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in actual):raise ValueError('Missing actual useful budget/singleton/seven-slot witnesses')
        path=folder/(phase+'.json')
        if not path.exists():continue
        interval=json.loads(path.read_text());start,end=interval['start_monotonic'],interval['end_monotonic'];measured=[r for r in responses if r['phase']==phase and not r['warmup']]
        if interval['responses']!=measured or peak([r for r in responses if r['phase']==phase])!=1 or any(not start<=r['before_ns']/1e9<r['after_ns']/1e9<=end for r in measured):raise ValueError('Changed explicit serial work interval')
        if len(measured)!=6:continue
        counts=[len(r['reply']['choices'][0]['token_ids']) for r in measured];elapsed=end-start;useful=sum(map(work,counts))
        measurements[phase]=dict(wall_seconds=elapsed,useful_FLOPs=useful,useful_BF16_reference_MFU_pct=100*useful/(elapsed*1124.1e12),
            uncached_prefill_tokens_per_full_wall_second=188934/elapsed,output_tokens_per_full_wall_second=sum(counts)/elapsed,
            decode_queries_excluding_first_per_full_wall_second=(sum(counts)-6)/elapsed,server_phase_rates=server_phase_rates(folder,phase,counts),
            hardware=hardware(run/'performance',start,end,spec['serving_gpu_uuids']),power_energy=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']))
    if passed and set(measurements)!=set(PHASES):raise ValueError('Missing one complete phase measurement')
    return dict(short_quality_screen_passed=passed,original_natural_responses=len(responses),public_correct=sum(public),independent_frozen_failed_phases=sorted(set(frozen_failures)),
        actual_native512_batches_verified=any(r['phase']=='native512' and r['total_tokens']==512 for r in steps),original_layer_assignment_verified=True,measurements=measurements,
        full_candidate_quality_qualified=False,sustained_50pct_qualified=False)


def audit():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-original-prefill512-20261018-v1';receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    for source,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest)!=digest:raise ValueError('Archived source changed')
    path=HERE/'prefill512_spec_v1.json'
    if sha(path)!=manifest['source_sha256'][str(path)]:raise ValueError('Admitted spec changed')
    spec=json.loads(path.read_text());location=job/'worker/campaign_location.json';run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report=dict(closed=True,receipt=receipt,short_screen_passed=False,full_candidate_quality_qualified=False,sustained_50pct_qualified=False)
    if receipt['exit_code']==0:
        report.update(evaluate(run,spec));report['collector_closure']=collector_closure(run/'performance')
        owners=json.loads((run/'prefill512_screen/actual_workers.json').read_text())
        if len(owners)!=6 or {(r['rank'],r['uuid']) for r in owners}!=set(enumerate(spec['serving_gpu_uuids'])):raise ValueError('Actual GPU owner map changed')
        coverage=bool(report['measurements']) and all(v['hardware']['all_six_DRAM_PCIe_coverage_passed'] and v['power_energy']['min_power_coverage']>=.995 for v in report['measurements'].values())
        report.update(hardware_energy_coverage_passed=coverage,short_screen_passed=report['short_quality_screen_passed'] and coverage)
        if report['short_quality_screen_passed']:
            m=report['measurements'];report['conservative_gain']=min(m[p]['wall_seconds'] for p in ('native2048_before','native2048_after'))/m['native512']['wall_seconds']
    else:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-12:])
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain'];destination=HERE.parent/'prefill512_original_v1';retain(job,destination/'queue')
    if run is not None:retain(run,destination/'run')
    report.update(scope='Original-placement native2K/512/2K short near32K screen. Original heterogeneous quality failure stays failed. No full1501/1458no-loss, nativeSWE or sustained600s milestone.',source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),path)})
    output=HERE/'prefill512_closed_audit_v1.json';output.write_text(json.dumps(report,indent=2)+'\n');print(output)


if __name__=='__main__':audit()
