import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys

STATE=Path('/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106')
ROOT=Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
DECIDE=Path('/home/kd/.codex/plugins/cache/compound-engineering-plugin/compound-engineering/3.36.1/skills/ce-optimize/scripts/decide.mjs')

def write(path,value):
    temporary=path.with_suffix(path.suffix+'.new')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
    assert json.loads(path.read_text())==value

def read_log():
    log=json.loads((STATE/'experiment-log.yaml').read_text())
    assert hashlib.sha256((STATE/'spec.yaml').read_bytes()).hexdigest()==log['approval']['spec_sha256']
    return log

def remaining():
    log=read_log();started=dt.datetime.fromisoformat(log['run_state']['phase3_started_at'])
    return 4*3600-(dt.datetime.now(dt.timezone.utc)-started).total_seconds()

def snapshot(samples):
    rates=[m['regression_resolve_rate'] for m in samples]
    return dict(metrics={'regression_resolve_rate':dict(samples=rates,aggregate=statistics.mean(rates))},gates=dict(contract_valid=all(m['contract_valid'] for m in samples),scoring_qualified=all(m['scoring_qualified'] for m in samples),unfinished_provider_calls=max(m['unfinished_provider_calls'] for m in samples)),cases={k:all(m['cases'][k] for m in samples) for k in samples[0]['cases']},sample_count=len(samples))

def file_hashes(directory):
    return {str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob('*') if p.is_file()}

def verify_frozen():
    frozen=json.loads((STATE/'freeze.json').read_text())
    assert file_hashes(STATE/'final-candidate')==frozen['files_sha256']
    assert file_hashes(STATE/'submissions/reference')==frozen['reference_sha256']

def freeze():
    assert not (STATE/'freeze.json').exists()
    log=read_log();eligible=[e for e in log['experiments'] if e.get('decision',{}).get('eligible') and e['decision']['next_measurement']=='holdout' and len(e['samples'])>=2]
    assert eligible,'No repeated development candidate qualifies for held-out confirmation'
    best=max(eligible,key=lambda e:e['decision']['rank_score'])
    source=Path(best['samples'][0]['submission']);target=STATE/'final-candidate'
    hashes=file_hashes(source)
    assert all(x['submission']==str(source) for x in best['samples'])
    shutil.copytree(source,target)
    assert hashes=={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest() for p in target.rglob('*') if p.is_file()}
    reference_hashes=file_hashes(STATE/'submissions/reference')
    assert reference_hashes==file_hashes(STATE/'reference-minimal-development-a/sources/candidate-submission')
    record=dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),candidate_id=best['id'],source=str(source),frozen_submission=str(target),files_sha256=hashes,reference_sha256=reference_hashes,selection='Highest decide.mjs rank among two-sample eligible development candidates; ties retain earlier candidate.',development_snapshot=best['snapshot'],git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),heldout_model_feedback_used=False)
    write(STATE/'freeze.json',record);log=read_log();log['phase']='confirmation';log['frozen_candidate']=record;log['confirmation']=dict(samples=[],status='pending');write(STATE/'experiment-log.yaml',log)
    print(json.dumps(record),flush=True)

def run(name,submission,partition,kind):
    verify_frozen()
    metrics=STATE/(name+'.metrics.json')
    if not metrics.exists():
        allowance=min(2400,int(remaining()-120))
        assert allowance>180,'Insufficient remaining bounded time'
        log=read_log();log['run_state'].update(status='running',pending_waits=[dict(kind='attached_confirmation',pid=os.getpid(),run=name,result_location=str(metrics),on_arrival='Persist exact confirmation sample; never revise frozen candidate from held-out feedback')]);write(STATE/'experiment-log.yaml',log)
        command=[sys.executable,str(ROOT/'benchmarks/official_adk/skill_accuracy.py'),'evaluate','--run',str(STATE/name),'--submission',str(submission),'--split',str(ROOT/'benchmarks/official_adk/skill_eval/split.json'),'--partition',partition,'--repository','/home/kd/Desktop/proj/gemma_swe','--gpu-uuid','GPU-1738707b-dfa6-96df-839a-a291d4272011','--image','sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9','--scoring-mask',str(ROOT/'benchmarks/official_adk/skill_eval/scoring-mask.json'),'--timeout-seconds',str(allowance),'--output',str(metrics)]
        with (STATE/'logs'/(name+'.metrics.stdout')).open('x') as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code=process.wait(timeout=allowance+110)
            except BaseException:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=100)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                raise
            assert code==0,f'Confirmation failed with exit{code}; retained log{stream.name}'
    data=json.loads(metrics.read_text());assert json.loads((STATE/name/'completion.json').read_text())['complete'];verify_frozen()
    log=read_log();group=log.setdefault(kind,dict(samples=[],status='running'))
    if not any(x['run']==name for x in group['samples']):group['samples'].append(dict(run=name,metrics_path=str(metrics),partition=partition,submission=str(submission),raw_resolved=data['resolved'],raw_tasks=data['cohort_size'],qualified_resolved=data['regression_resolved'],qualified_tasks=data['regression_tasks']))
    log['run_state']['pending_waits']=[];write(STATE/'experiment-log.yaml',log)
    print(json.dumps(dict(run=name,raw=f"{data['resolved']}/{data['cohort_size']}",qualified=f"{data['regression_resolved']}/{data['regression_tasks']}",seconds=data['elapsed_seconds'],watts=data['mean_power_w'])),flush=True)
    return data

def holdout():
    frozen=json.loads((STATE/'freeze.json').read_text());reference=[];candidate=[]
    for suffix in ['a','b']:
        reference.append(run('final-reference-holdout-'+suffix,STATE/'submissions/reference','holdout','confirmation'))
        candidate.append(run('final-candidate-holdout-'+suffix,STATE/'final-candidate','holdout','confirmation'))
    log=read_log();entry=next(e for e in log['experiments'] if e['id']==frozen['candidate_id'])
    payload=dict(spec=json.loads((STATE/'spec.yaml').read_text()),baseline=log['baseline'],candidate=entry['snapshot'],holdout=dict(baseline=snapshot(reference),candidate=snapshot(candidate)))
    write(STATE/'final-decision.payload.json',payload)
    decision=json.loads(subprocess.check_output(['node',str(DECIDE),str(STATE/'final-decision.payload.json')],text=True));write(STATE/'final-decision.json',decision)
    log=read_log();entry=next(e for e in log['experiments'] if e['id']==frozen['candidate_id']);entry['comparisons'].append(dict(kind='holdout',baseline_runs=['final-reference-holdout-a','final-reference-holdout-b'],candidate_runs=['final-candidate-holdout-a','final-candidate-holdout-b'],machine='single-RTX5090-GPU-1738707b',measured_by='primary-agent fixed official ADK driver',baseline=payload['holdout']['baseline'],candidate=payload['holdout']['candidate'],decision_path=str(STATE/'final-decision.json')));entry['decision']=decision;entry['outcome']='confirmed_unintegrated' if decision['decision']=='keep' and decision['next_measurement']=='none' else decision['decision'];log['confirmation'].update(status='complete',decision=decision);write(STATE/'experiment-log.yaml',log);print(json.dumps(dict(final_decision=decision)),flush=True)

def interrupted(signum,frame):raise KeyboardInterrupt

if __name__=='__main__':
    signal.signal(signal.SIGTERM,interrupted)
    mode=sys.argv[1]
    if mode=='freeze':freeze()
    elif mode=='holdout':holdout()
    elif mode=='all':
        run('final-reference-all',STATE/'submissions/reference','all','full_audit')
        run('final-candidate-all',STATE/'final-candidate','all','full_audit')
    else:raise ValueError(mode)
