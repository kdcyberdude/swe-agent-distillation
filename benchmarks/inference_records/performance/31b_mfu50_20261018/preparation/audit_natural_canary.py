"""Independent no-loss audit of the closed26-response natural canary."""
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[5];PERF=ROOT/'benchmarks/training_perf';HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(PERF))
from inference_adk_31b_functional import CAPS,choices
from inference_quality import code_answer,datasets,numeric_answer,sandbox

JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-request-isolated-natural-canary-20261018-v1'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def audit():
    if not (JOB/'receipt.json').exists():raise ValueError('Require closed natural-canary receipt')
    specpath=HERE/'request_pipeline_natural_canary_spec_v1.json';spec=json.loads(specpath.read_text())
    receipt=json.loads((JOB/'receipt.json').read_text());job=json.loads((JOB/'job.json').read_text())
    # Verify snapshots rather than requiring historical imported files to stay frozen forever.
    pins={}
    for name,digest in job['source_sha256'].items():
        snapshot=JOB/'sources'/digest
        if not snapshot.exists() or sha(snapshot)!=digest:raise ValueError('Archived canary source differs: '+name)
        pins[name]=digest
    for name,digest in spec['b1_reference']['sha256'].items():
        if sha(Path(name))!=digest:raise ValueError('Qualified B1 reference changed')
    location=JOB/'worker/campaign_location.json'
    candidates=list((Path(spec['prepared'])/'runs').iterdir()) if (Path(spec['prepared'])/'runs').exists() else []
    directory=Path(json.loads(location.read_text())['directory']) if location.exists() else candidates[0] if len(candidates)==1 else None
    result=dict(completed=receipt['exit_code']==0 and not receipt['timed_out'],promoted=False,receipt=receipt,
        archived_source_pins_verified=len(pins),full_quality_qualified=False,sustained_50pct_qualified=False,
        canary_passed=False,source_sha256={str(p):sha(p) for p in [JOB/'receipt.json',JOB/'job.json',specpath,Path(__file__).resolve()]})
    if directory is not None:
        folder=directory/'request_pipeline_canary';requests=folder/'requests.jsonl';responses=folder/'responses.jsonl';stored=folder/'grades.jsonl'
        load=lambda p:[json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
        inputs={(r['dataset'],r['index']):r for r in load(Path(spec['reference_requests']))}
        stock={(r['dataset'],r['index']):r for r in load(Path(spec['b1_reference']['outputs']))}
        scores={(r['dataset'],r['index']):r['passed'] for r in load(Path(spec['b1_reference']['grades']))}
        calls=load(requests);replies=load(responses);bycall={r['call']:r for r in replies};grades=load(stored)
        actual={};independent=[];losses=[];unstable=[];previous={};data=datasets(spec)
        for call in calls:
            if call['call'] not in bycall:continue
            kind,index=call['dataset'],call['index'];key=kind,index;payload=call['payload'];prompt=inputs[key]['prompt_token_ids']
            expected=dict(model=spec['overrides']['model'],prompt=prompt,add_special_tokens=False,
                temperature=0.,seed=42,max_tokens=CAPS[kind],return_token_ids=True)
            if payload!=expected:raise ValueError('Natural prompt, cap, seed or stopping changed')
            row=bycall[call['call']];choice=choices(row['reply'],[prompt],CAPS[kind])[0]
            exact=all(choice[k]==stock[key][k] for k in ['token_ids','text'])
            if exact:passed=scores[key]
            elif kind=='humaneval':passed=sandbox(code_answer(choice['text'],data[kind][index]),data[kind][index],spec['docker_image'])
            else:
                answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
            record=dict(repeat=call['repeat'],dataset=kind,index=index,native_B1_passed=scores[key],candidate_passed=bool(passed),
                native_B1_tokens_and_text_identical=exact)
            independent.append(record);actual[call['repeat'],kind,index]=record
            if scores[key] and not passed:losses.append(dict(dataset=kind,index=index))
            if call['repeat'] and any(choice[k]!=previous[key][k] for k in ['token_ids','text','finish_reason']):
                unstable.append(dict(dataset=kind,index=index))
            previous[key]=choice
        expected={(repeat,kind,index) for repeat in range(2) for kind,indices in
            [('gsm8k',range(828,834)),('humaneval',range(126,132)),('gsm8k',[340])] for index in indices}
        checks=[]
        for p in folder.glob('*.metrics.json'):
            values=json.loads(p.read_text())['metrics'];v=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
            checks.append(bool(v) and all(x==0 for x in v));result['source_sha256'][str(p)]=sha(p)
        steps=load(directory/'request_pipeline_steps.jsonl');useful=[r for r in steps if r['total_tokens']]
        isolated=bool(useful) and all(r['isolated'] and len(r['scheduled'])==1 and r['pipeline_batches']==7 for r in useful)
        events=sorted([(r['before_ns'],1) for r in replies]+[(r['after_ns'],-1) for r in replies]);active=peak=0
        for _,change in events:active+=change;peak=max(peak,active)
        complete=len(calls)==len(replies)==len(bycall)==len(independent)==26 and actual.keys()==expected
        stored_match=grades==independent
        result.update(run=str(directory),completed_responses=len(replies),complete_26_natural_responses=complete,
            independent_native_correct_losses=losses,independent_repeat_mismatches=unstable,
            stored_grades_match_independent=stored_match,zero_preemptions=len(checks)==8 and all(checks),
            actual_single_request_batches_verified=isolated,HTTP_peak=peak,
            newly_correct_GSM340_both_repeats_pass=all(actual.get((r,'gsm8k',340),{}).get('candidate_passed',False) for r in [0,1]))
        result['canary_passed']=(result['completed'] and complete and stored_match and not losses and not unstable
            and result['zero_preemptions'] and isolated and peak==6)
        (HERE/'request_pipeline_natural_canary_independent_grades_v1.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in independent))
        for p in [requests,responses,stored,directory/'request_pipeline_steps.jsonl',directory/'summary.json']:
            if p.exists():result['source_sha256'][str(p)]=sha(p)
    result['scope']='Independent short natural-canary audit only. Every originalcorrect case in this subset is required; all1458 referencecorrect cases still require full1501 qualification. No final600s/50% or policy promotion; no GPU successor admitted.'
    target=HERE/'request_pipeline_natural_canary_closed_audit_v1.json';target.write_text(json.dumps(result,indent=2)+'\n')
    retainer=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'
    retain=runpy.run_path(str(retainer))['retain'];retain(JOB,HERE.parent/'request_pipeline_natural_canary_v1/queue')
    if directory is not None:retain(directory,HERE.parent/'request_pipeline_natural_canary_v1/run')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','receipt','scope']},indent=2))
    return result


if __name__=='__main__':audit()
