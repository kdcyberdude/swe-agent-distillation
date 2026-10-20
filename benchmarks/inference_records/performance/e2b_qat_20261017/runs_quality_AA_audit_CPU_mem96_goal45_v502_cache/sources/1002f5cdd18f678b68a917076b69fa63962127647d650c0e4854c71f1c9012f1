"""Independently validate a closed full QAT functional receipt, without rerunning generation or grading."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_quality import COUNTS,MODEL,inputs,payload
from inference_adk_qat_quality_benchmark_gate import assess
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text())

def audit(job):
    manifest,launch,receipt=[load(job/n) for n in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and not receipt['timed_out'] and receipt['finished_utc']
    assert manifest['source_sha256']==launch['source_sha256'] and manifest['gpus']==list(range(6))
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    command=manifest['command'];specpath=Path(command[command.index('--spec')+1])
    spec=load(job/'sources'/manifest['source_sha256'][str(specpath)])
    q=spec['quality'];data,prompts=inputs(q)
    expected={(r['dataset'],r['index']):r for r in prompts}
    location=load(job/'worker/campaign_location.json');run=Path(location['directory'])
    completion=load(job/'worker/completion.json');summary=load(run/'functional/summary.json')
    assert completion['completed'] and not completion['campaign_error'] and not completion['promoted']
    assert not completion['valid_600second_window']
    outputs=run/'functional/outputs.jsonl';rows=[json.loads(l) for l in outputs.read_text().splitlines()]
    assert len(rows)==sum(COUNTS.values()) and {(r['dataset'],r['index']) for r in rows}==set(expected)
    reference={}
    if q['mode']=='candidate':
        assert sha(Path(q['reference']))==q['reference_sha256']
        reference={(r['dataset'],r['index']):r for r in map(json.loads,Path(q['reference']).read_text().splitlines())}
        assert reference.keys()==expected.keys()
    interval={i:[] for i in range(6)};losses=[];finishes=Counter();scores=Counter()
    for r in rows:
        key=r['dataset'],r['index'];original=expected[key];request=payload(MODEL,original)
        assert r['model']==MODEL and r['rank']==r['index']%6 and type(r['passed']) is bool
        assert r['prompt_token_ids']==original['prompt_token_ids'] and r['request']==request
        assert r['checkpoint_sha256']==spec['checkpoint_files']['model.safetensors']['sha256']
        reply=r['reply'];assert len(reply['choices'])==1
        choice=reply['choices'][0];usage=reply['usage']
        assert usage['prompt_tokens']==len(request['prompt']) and usage['completion_tokens']==len(choice['token_ids'])>0
        assert usage['completion_tokens']<=request['max_tokens'] and sum((usage['prompt_tokens'],usage['completion_tokens']))<=32768
        assert choice['finish_reason'] in ('stop','length')
        assert r['before_ns']<=r['after_ns']
        interval[r['rank']].append((r['before_ns'],r['after_ns']))
        finishes[choice['finish_reason']]+=1;scores[r['dataset']]+=r['passed']
        if reference:
            old=reference[key]
            assert r['reference_passed']==old['passed']
            assert r['token_identical']==(choice['token_ids']==old['reply']['choices'][0]['token_ids'])
            if old['passed'] and not r['passed']:losses.append(dict(dataset=r['dataset'],index=r['index']))
    if q['mode']=='reference':
        for values in interval.values():
            values.sort();assert all(a[1]<=b[0] for a,b in zip(values,values[1:]))
    assert summary['complete'] and summary['examples']==len(rows)
    assert summary['scores']=={k:dict(correct=scores[k],total=n) for k,n in COUNTS.items()}
    paired=assess(rows,COUNTS) if reference else None
    assert summary['paired_quality']==paired
    assert summary['paired_quality_passed']==bool(paired and paired['paired_quality_passed'])
    if reference:assert sorted(summary['newly_incorrect_cases'],key=str)==sorted(losses,key=str)
    return dict(passed=True,full_corpus_complete=True,mode=q['mode'],model=MODEL,examples=len(rows),scores=summary['scores'],
        newly_incorrect_cases=losses,paired_quality=paired,paired_quality_passed=bool(paired and paired['paired_quality_passed']),finish_reasons=dict(finishes),
        source_pins_verified=len(manifest['source_sha256']),queue_receipt_sha256=sha(job/'receipt.json'),
        checkpoint_sha256=spec['checkpoint_files']['model.safetensors']['sha256'],spec_sha256=manifest['source_sha256'][str(specpath)],
        outputs=str(outputs),outputs_sha256=sha(outputs),server_config_sha256=sha(run/'server_config.json'),
        run=str(run),promoted=False,
        scope='Closed source-pinned full functional receipt, request/usage/context/rank/policy/grade-accounting validation. Reference has one nonoverlapping request per replica. Original host grader is not rerun; no ADK task accuracy or sustained MFU qualification.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('job',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=audit(args.job);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
