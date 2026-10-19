"""Regrade the closed failed prefix without inventing a missing summary or interval."""
import json
from pathlib import Path
import sys

from audit_partition import HERE,ROOT,sha
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_quality import datasets,numeric_answer


def regrade(requests,responses,logged,inputs,answers,stock,scores):
    indices=[85,408,340,828,829,830,831]
    if len(requests)!=7 or len(responses)!=7 or len(logged)!=7:raise ValueError('Require the complete closed seven-call prefix')
    grades=[]
    for call,(request,response,record,index) in enumerate(zip(requests,responses,logged,indices,strict=True),1):
        key='gsm8k',index;payload=request['payload'];reply=response['reply'];choice=reply['choices'][0]
        if (request['call'],response['call'],request['repeat'],request['dataset'],request['index'])!=(call,call,0,'gsm8k',index):raise ValueError('Changed canonical failed prefix')
        expected=dict(model=payload['model'],prompt=inputs[key],add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
        if payload!=expected or scores[key] is not True or len(reply['choices'])!=1 or choice['index']!=0 or choice['finish_reason'] not in ('stop','length') or not 1<=len(choice['token_ids'])<=512:raise ValueError('Original prompt/natural policy changed')
        usage=reply['usage']
        if usage['prompt_tokens']!=len(inputs[key]) or usage['completion_tokens']!=len(choice['token_ids']) or usage['prompt_tokens_details']['cached_tokens']!=0:raise ValueError('Changed useful work/cache')
        answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(answers[index]['answer'])
        exact=all(choice[k]==stock[key][k] for k in ('token_ids','text'))
        grade=dict(call=call,repeat=0,dataset='gsm8k',index=index,native_B1_passed=True,candidate_passed=passed,native_B1_tokens_and_text_identical=exact)
        if record!=grade:raise ValueError('Independent grade differs from retained controller grade')
        if not passed and call!=7:raise ValueError('Continued after an earlier public failure')
        grades.append(grade)
    if grades[-1]['candidate_passed']:raise ValueError('Missing the retained first public loss')
    return grades


def recover():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-native1k-natural-canary-20261018-v1'
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    if receipt['exit_code']!=1 or receipt['timed_out']:raise ValueError('Require the original closed controller failure')
    for source,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest)!=digest:raise ValueError('Archived admitted source changed')
    spec_path=HERE/'budget_canary_spec_v1.json';spec=json.loads(spec_path.read_text())
    if sha(spec_path)!=manifest['source_sha256'][str(spec_path)]:raise ValueError('Admitted spec changed')
    ref=spec['b1_reference']
    for path,digest in ref['sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('Original qualified B1 reference changed')
    run=Path(json.loads((job/'worker/campaign_location.json').read_text())['directory']);folder=run/'budget_canary'
    def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
    inputs={(v['dataset'],v['index']):v['prompt_token_ids'] for v in rows(Path(spec['reference_requests']))}
    stock={(v['dataset'],v['index']):v for v in rows(Path(ref['outputs']))};scores={(v['dataset'],v['index']):v['passed'] for v in rows(Path(ref['grades']))}
    requests,responses,logged=[rows(folder/name) for name in ('requests.jsonl','responses.jsonl','grades.jsonl')]
    grades=regrade(requests,responses,logged,inputs,datasets(spec)['gsm8k'],stock,scores)
    steps=[v for v in rows(run/'request_pipeline_steps.jsonl') if v['phase']=='quality_canary' and v['total_tokens']]
    if not steps or any(v['isolated'] or v['token_budget']!=1024 or v['total_tokens']>1024 or len(v['scheduled'])!=1 or v['pipeline_batches']!=7 for v in steps):raise ValueError('Changed native scheduler witnesses')
    counts=spec['pp_layer_partition'];sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_31b_partition_screen import verify_placement
    for name in ('placement_before','placement_after'):verify_placement(json.loads((folder/(name+'.json')).read_text())['results'],counts)
    result=dict(closed=True,original_exit_code=receipt['exit_code'],short_canary_passed=False,full_quality_qualified=False,sustained_50pct_qualified=False,
        independent_grades=grades,first_original_correct_loss=dict(dataset='gsm8k',index=831),completed_responses=7,
        maximum_prompt_tokens=max(len(v['payload']['prompt']) for v in requests),maximum_actual_scheduled_tokens=max(v['total_tokens'] for v in steps),
        actual_native_1K_cap_and_singleton_7_slots_verified=True,actual_full_1K_batches_observed=False,
        controller_failure='After the first public loss, an inappropriate assertion required a full1K batch from short math prompts. No result.json/work interval was written. Original exit1 and all bytes remain intact.',
        interpretation='The public quality loss precedes the reporting assertion. Every prompt and actual batch is below1K, so the cap never splits these prompts. Layer placement or cross-engine numeric variation needs a fresh matched diagnostic. No complete interval/power/MFU claim is recovered.',
        source_sha256={str(p):sha(p) for p in (Path(__file__).resolve(),spec_path)})
    output=HERE/'budget_canary_failure_recovery_v1.json';output.write_text(json.dumps(result,indent=2)+'\n');print(output)


if __name__=='__main__':recover()
