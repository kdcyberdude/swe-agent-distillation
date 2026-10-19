"""Independently close both matched case831 placement diagnostics."""
import json
from pathlib import Path
import runpy
import sys

from audit_partition import ROOT,HERE,collector_closure,peak,sha
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_31b_partition_screen import verify_placement
from inference_adk_metrics import parse_metrics
from inference_adk_readout_10m import boards,hardware
from inference_quality import datasets,numeric_answer


def regrade(requests,responses,prompt,answer,stock,model):
    budgets=[2048,1024,2048,1024]
    if len(requests)!=4 or len(responses)!=4 or not 0<len(prompt)<1024:raise ValueError('Require four original short case831 observations')
    grades=[];choices=[]
    for call,(request,response,budget) in enumerate(zip(requests,responses,budgets,strict=True),1):
        phase='case831_'+str(call)
        payload=dict(model=model,prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
        if request!=dict(call=call,phase=phase,dataset='gsm8k',index=831,token_budget=budget,payload=payload) or response['call']!=call:raise ValueError('Changed matched order/prompt/policy')
        reply=response['reply'];choice=reply['choices'][0];usage=reply['usage']
        if len(reply['choices'])!=1 or choice['index']!=0 or not 1<=len(choice['token_ids'])<=512 or choice['finish_reason'] not in ('stop','length'):raise ValueError('Changed natural response contract')
        if usage['prompt_tokens']!=len(prompt) or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Changed useful work/cache')
        predicted=numeric_answer(choice['text']);passed=predicted is not None and predicted==numeric_answer(answer)
        grades.append(dict(call=call,token_budget=budget,original_correct=True,public_grader_passed=passed,
            original_B1_tokens_and_text_identical=all(choice[k]==stock[k] for k in ('token_ids','text'))));choices.append(choice)
    return dict(grades=grades,all_four_public_correct=all(g['public_grader_passed'] for g in grades),
        all_four_token_text_finish_identical=all(all(c[k]==choices[0][k] for k in ('token_ids','text','finish_reason')) for c in choices[1:]))


def evaluate(run,spec):
    folder=run/'partition_quality_diagnostic';summary=json.loads((folder/'result.json').read_text());key='gsm8k',831
    def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
    ref=spec['b1_reference']
    for path,digest in ref['sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original B1 reference changed')
    inputs={(r['dataset'],r['index']):r['prompt_token_ids'] for r in rows(Path(spec['reference_requests']))};stock={(r['dataset'],r['index']):r for r in rows(Path(ref['outputs']))}
    scores={(r['dataset'],r['index']):r['passed'] for r in rows(Path(ref['grades']))}
    if scores[key] is not True:raise ValueError('Require original correct case831')
    requests=rows(folder/'requests.jsonl');responses=rows(folder/'responses.jsonl')
    result=regrade(requests,responses,inputs[key],datasets(spec)['gsm8k'][831]['answer'],stock[key],spec['overrides']['model'])
    if any(summary[k]!=result[k] for k in result) or json.loads((folder/'grades.json').read_text())!=result['grades']:raise ValueError('Controller and independent grades differ')
    if peak(responses)!=1:raise ValueError('Not globally serial')
    for name in ('placement_before','placement_after'):verify_placement(json.loads((folder/(name+'.json')).read_text())['results'],spec['pp_layer_partition'])
    for name in ('before','after'):
        metric=json.loads((folder/(name+'.metrics.json')).read_text());values=parse_metrics(metric['raw']);counters=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
        if values!=metric['metrics'] or not counters or any(v!=0 for v in counters):raise ValueError('Missing/nonzero raw preemption counter')
    steps=[r for r in rows(run/'request_pipeline_steps.jsonl') if r['phase'].startswith('case831_') and r['total_tokens']]
    for call,budget in enumerate((2048,1024,2048,1024),1):
        actual=[r for r in steps if r['phase']=='case831_'+str(call)]
        if not actual or any(r['isolated'] or r['token_budget']!=budget or r['total_tokens']>=1024 or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in actual):raise ValueError('Budget bound or missing singleton/slot witness')
    start,end=summary['quality_start_monotonic'],summary['quality_end_monotonic']
    if any(not start<=r['before_ns']/1e9<r['after_ns']/1e9<=end for r in responses):raise ValueError('Responses outside explicit work interval')
    result.update(pp_layer_partition=spec['pp_layer_partition'],original_prompt_tokens=len(inputs[key]),budget_never_binds=True,maximum_scheduled_tokens=max(r['total_tokens'] for r in steps),
        quality_start_monotonic=start,quality_end_monotonic=end,full_quality_qualified=False,sustained_50pct_qualified=False)
    return result


def audit():
    reports={};retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    for name in ('heterogeneous','original'):
        job=ROOT/('benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-831-placement-'+name+'-20261018-v1')
        receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
        for source,digest in manifest['source_sha256'].items():
            if sha(job/'sources'/digest)!=digest:raise ValueError('Archived admitted source changed')
        path=HERE/('partition_quality_'+name+'_spec_v1.json')
        if sha(path)!=manifest['source_sha256'][str(path)]:raise ValueError('Admitted diagnostic changed')
        spec=json.loads(path.read_text());run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
        report=dict(closed=True,receipt=receipt,diagnostic_complete=receipt['exit_code']==0)
        if receipt['exit_code']==0:
            report.update(evaluate(run,spec));report['collector_closure']=collector_closure(run/'performance')
            start,end=report['quality_start_monotonic'],report['quality_end_monotonic'];report['power_energy']=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']);report['hardware']=hardware(run/'performance',start,end,spec['serving_gpu_uuids'])
            report['observation_coverage_passed']=report['power_energy']['min_power_coverage']>=.995 and report['hardware']['all_six_DRAM_PCIe_coverage_passed']
        else:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-12:])
        destination=HERE.parent/('partition_quality_'+name+'_v1');retain(job,destination/'queue');retain(run,destination/'run');reports[name]=report
    complete=all(v['diagnostic_complete'] for v in reports.values())
    result=dict(closed=True,diagnostics=reports,full_quality_qualified=False,sustained_50pct_qualified=False,original_canary_remains_failed=True,
        placement_regression_reproduced=complete and not any(g['public_grader_passed'] for g in reports['heterogeneous']['grades']) and reports['original']['all_four_public_correct'] and all(v['all_four_token_text_finish_identical'] for v in reports.values()),
        scope='Two fresh engines, four natural original case831 observations per placement, same2K/1K/2K/1K budget order. Public regrade and actual unbound budgets distinguish placement from cap for this case. Standalone tests do not replay the preceding six calls from the failed canary. No full-corpus, performance or sustained promotion.',
        narrative_erratum='The admission prose says149-token case831; the canonical original prompt and actual payload are117tokens.149 was the maximum across the seven failed-canary inputs. Exact original prompt checks and actual unbound-budget witnesses remain binding; no admitted bytes are rewritten.',
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    output=HERE/'partition_quality_closed_audit_v1.json';output.write_text(json.dumps(result,indent=2)+'\n');print(output)


if __name__=='__main__':audit()
