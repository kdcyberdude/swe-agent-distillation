"""Independently regrade all21 original-prefix observations per placement."""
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

INDICES=(85,408,340,828,829,830,831)


def regrade(requests,responses,inputs,answers,stock,model):
    if len(requests)!=21 or len(responses)!=21:raise ValueError('Require all21 causal observations')
    grades=[];choices={};expected=[(repeat,budget,index) for repeat,budget in enumerate((1024,2048,1024)) for index in INDICES]
    for call,(request,response,(repeat,budget,index)) in enumerate(zip(requests,responses,expected,strict=True),1):
        phase='prefix_'+str(repeat);prompt=inputs[index];payload=dict(model=model,prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
        if request!=dict(call=call,repeat=repeat,phase=phase,dataset='gsm8k',index=index,token_budget=budget,payload=payload) or response['call']!=call or not 0<len(prompt)<1024:raise ValueError('Changed original prefix/order/policy')
        reply=response['reply'];choice=reply['choices'][0];usage=reply['usage']
        if len(reply['choices'])!=1 or choice['index']!=0 or not 1<=len(choice['token_ids'])<=512 or choice['finish_reason'] not in ('stop','length'):raise ValueError('Changed natural response contract')
        if usage['prompt_tokens']!=len(prompt) or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Changed work/cache')
        answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(answers[index]['answer'])
        grades.append(dict(call=call,repeat=repeat,dataset='gsm8k',index=index,token_budget=budget,original_correct=True,public_grader_passed=passed,
            original_B1_tokens_and_text_identical=all(choice[k]==stock[index][k] for k in ('token_ids','text'))));choices[repeat,index]=choice
    comparisons={str(repeat):{str(i):all(choices[repeat,i][k]==choices[0,i][k] for k in ('token_ids','text','finish_reason')) for i in INDICES} for repeat in (1,2)}
    return dict(grades=grades,all21_public_correct=all(g['public_grader_passed'] for g in grades),same_engine_prefix_comparisons=comparisons,
        all_prefixes_token_text_finish_identical=all(all(v.values()) for v in comparisons.values()))


def evaluate(run,spec):
    folder=run/'prefix_replay';summary=json.loads((folder/'result.json').read_text());ref=spec['b1_reference']
    def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
    for path,digest in ref['sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original B1 reference changed')
    inputs={r['index']:r['prompt_token_ids'] for r in rows(Path(spec['reference_requests'])) if r['dataset']=='gsm8k'};stock={r['index']:r for r in rows(Path(ref['outputs'])) if r['dataset']=='gsm8k'}
    scores={(r['dataset'],r['index']):r['passed'] for r in rows(Path(ref['grades']))}
    if any(scores['gsm8k',i] is not True for i in INDICES):raise ValueError('Original correct prefix changed')
    requests,responses=rows(folder/'requests.jsonl'),rows(folder/'responses.jsonl');result=regrade(requests,responses,inputs,datasets(spec)['gsm8k'],stock,spec['overrides']['model'])
    if any(summary[k]!=result[k] for k in result) or json.loads((folder/'grades.json').read_text())!=result['grades']:raise ValueError('Controller/independent grades differ')
    failed=HERE.parent/'budget_natural_canary_v1/run/budget_canary/requests.jsonl';old=rows(failed)
    if [r['payload'] for r in requests[:7]]!=[r['payload'] for r in old]:raise ValueError('First original failed prefix not exactly replayed')
    if peak(responses)!=1:raise ValueError('Changed serial quality policy')
    for name in ('placement_before','placement_after'):verify_placement(json.loads((folder/(name+'.json')).read_text())['results'],spec['pp_layer_partition'])
    for name in ('before','after'):
        value=json.loads((folder/(name+'.metrics.json')).read_text());parsed=parse_metrics(value['raw']);counters=[v for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{')]
        if parsed!=value['metrics'] or not counters or any(v!=0 for v in counters):raise ValueError('Missing/nonzero raw preemption metric')
    steps=[r for r in rows(run/'request_pipeline_steps.jsonl') if r['phase'].startswith('prefix_') and r['total_tokens']]
    for repeat,budget in enumerate((1024,2048,1024)):
        actual=[r for r in steps if r['phase']=='prefix_'+str(repeat)]
        if not actual or any(r['isolated'] or r['token_budget']!=budget or r['total_tokens']>=1024 or len(r['scheduled'])!=1 or r['pipeline_batches']!=7 for r in actual):raise ValueError('Budget bound or changed native scheduler policy')
    start,end=summary['quality_start_monotonic'],summary['quality_end_monotonic']
    if any(not start<=r['before_ns']/1e9<r['after_ns']/1e9<=end for r in responses):raise ValueError('Work outside explicit interval')
    result.update(pp_layer_partition=spec['pp_layer_partition'],quality_start_monotonic=start,quality_end_monotonic=end,budget_never_binds=True,
        first_seven_original_payloads_identical=True,full_quality_qualified=False,sustained_50pct_qualified=False)
    return result


def audit():
    reports={};retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    for name in ('heterogeneous','original'):
        job=ROOT/('benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-prefix-replay-'+name+'-20261018-v1');receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
        for source,digest in manifest['source_sha256'].items():
            if sha(job/'sources'/digest)!=digest:raise ValueError('Archived admitted source changed')
        path=HERE/('prefix_replay_'+name+'_spec_v1.json')
        if sha(path)!=manifest['source_sha256'][str(path)]:raise ValueError('Admitted replay changed')
        spec=json.loads(path.read_text());location=job/'worker/campaign_location.json';run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
        report=dict(closed=True,receipt=receipt,diagnostic_complete=receipt['exit_code']==0)
        if receipt['exit_code']==0:
            report.update(evaluate(run,spec));report['collector_closure']=collector_closure(run/'performance')
            start,end=report['quality_start_monotonic'],report['quality_end_monotonic'];report['power_energy']=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']);report['hardware']=hardware(run/'performance',start,end,spec['serving_gpu_uuids'])
            report['observation_coverage_passed']=report['power_energy']['min_power_coverage']>=.995 and report['hardware']['all_six_DRAM_PCIe_coverage_passed']
        else:report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-12:])
        destination=HERE.parent/('prefix_replay_'+name+'_v1');retain(job,destination/'queue')
        if run is not None:retain(run,destination/'run')
        reports[name]=report
    result=dict(closed=True,diagnostics=reports,original_canary_remains_failed=True,full_quality_qualified=False,sustained_50pct_qualified=False,
        scope='Matched original seven-call prefix in1K/2K/1K order per fresh startup-fixed placement. Public correctness and repeat identity are observations; every original failed gate remains retained. No full-corpus or performance promotion.',
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    output=HERE/'prefix_replay_closed_audit_v1.json';output.write_text(json.dumps(result,indent=2)+'\n');print(output)


if __name__=='__main__':audit()
