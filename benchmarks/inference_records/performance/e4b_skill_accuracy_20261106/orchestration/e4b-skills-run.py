import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

STATE = Path('/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106')
ROOT = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
DECIDE = Path('/home/kd/.codex/plugins/cache/compound-engineering-plugin/compound-engineering/3.36.1/skills/ce-optimize/scripts/decide.mjs')

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')
    assert json.loads(path.read_text()) == value

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def record(identifier, run, submission, partition):
    log_path = STATE/'experiment-log.yaml'
    log = json.loads(log_path.read_text())
    spec = json.loads((STATE/'spec.yaml').read_text())
    assert hashlib.sha256((STATE/'spec.yaml').read_bytes()).hexdigest() == log['approval']['spec_sha256']
    metrics_path = STATE/(run + '.metrics.json')
    metrics = json.loads(metrics_path.read_text())
    entries = log['experiments']
    entry = next((x for x in entries if x['id'] == identifier), None)
    if entry is None:
        hypothesis = next(x for x in log['hypothesis_backlog'] if x['id'] == identifier)
        entry = dict(id=identifier, hypothesis=hypothesis['description'], opportunity=hypothesis['opportunity'], category=hypothesis['category'], samples=[], comparisons=[], created_at=now())
        entries.append(entry)
    sample = dict(run=run, partition=partition, metrics_path=str(metrics_path), submission=str(submission), candidate_manifest_sha256=hashlib.sha256((submission/'candidate.json').read_bytes()).hexdigest(), timestamp=now())
    if not any(x['run'] == run for x in entry['samples']):
        entry['samples'].append(sample)
    # Write CP3 before making a decision.
    write(log_path, log)
    samples = [json.loads(Path(x['metrics_path']).read_text()) for x in entry['samples'] if x['partition'] == 'development']
    rates = [x['regression_resolve_rate'] for x in samples]
    snapshot = dict(metrics={'regression_resolve_rate':dict(samples=rates,aggregate=statistics.mean(rates))}, gates=dict(contract_valid=all(x['contract_valid'] for x in samples),scoring_qualified=all(x['scoring_qualified'] for x in samples),unfinished_provider_calls=max(x['unfinished_provider_calls'] for x in samples)), cases={key:all(x['cases'][key] for x in samples) for key in samples[0]['cases']},sample_count=len(samples))
    payload = dict(spec=spec, baseline=log['baseline'], candidate=snapshot)
    decision_path=STATE/'analysis'/(identifier+'-decision-'+str(len(samples))+'.json')
    write(decision_path.with_suffix('.payload.json'),payload)
    result=subprocess.run(['node',str(DECIDE),str(decision_path.with_suffix('.payload.json'))],capture_output=True,text=True,check=True)
    decision=json.loads(result.stdout)
    write(decision_path,decision)
    log=json.loads(log_path.read_text())
    entry=next(x for x in log['experiments'] if x['id']==identifier)
    entry['snapshot']=snapshot
    entry['decision']=decision
    entry['outcome']='development_pool_'+decision.get('outcome',decision.get('decision','measured'))
    comparison=dict(kind='standalone',sample_count=len(samples),baseline_runs=log['baseline']['runs'],candidate_runs=[x['run'] for x in entry['samples'] if x['partition']=='development'],machine='single-RTX5090-GPU-1738707b',measured_by='primary-agent official ADK driver',decision_path=str(decision_path))
    if comparison not in entry['comparisons']: entry['comparisons'].append(comparison)
    next(x for x in log['hypothesis_backlog'] if x['id']==identifier)['status']='measured'
    started=datetime.datetime.fromisoformat(log['run_state']['phase3_started_at'])
    log['run_state'].update(status='running',pending_waits=[],tick=log['run_state']['tick']+1,active_seconds=(datetime.datetime.now(datetime.timezone.utc)-started).total_seconds())
    write(log_path,log)
    digest=['# E4B development strategy','', 'Reference qualified rate: 4/61 and 6/61; raw6/84 and9/84. No held-out model feedback has been used.','', 'Candidates remain unpromoted until repeated development and frozen held-out confirmation.','']
    for e in log['experiments']:
        rates=e.get('snapshot',{}).get('metrics',{}).get('regression_resolve_rate',{}).get('samples',[])
        digest.append(f"- {e['id']}: {rates}; {json.dumps(e.get('decision',{}),sort_keys=True)}")
    digest+=['','Recurring reference themes: context rejection12–17tasks; whole-file context; malformed scripted edits; callable identities; transport key accounting; schema ownership; terminal policy and cell geometry. HTTP has no qualified development outcomes.','Next: test bounded native file tools, then category skills, sampling and feedback rewrites. Keep scoring, split, model, context and host compaction fixed.']
    (STATE/'strategy-digest.md').write_text('\n'.join(digest)+'\n')
    assert identifier in (STATE/'strategy-digest.md').read_text()
    print(json.dumps(dict(id=identifier,run=run,raw=f"{metrics['resolved']}/{metrics['cohort_size']}",qualified=f"{metrics['regression_resolved']}/{metrics['regression_tasks']}",seconds=metrics['elapsed_seconds'],watts=metrics['mean_power_w'],decision=decision)),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','record']);p.add_argument('identifier');p.add_argument('name');p.add_argument('submission',type=Path);p.add_argument('--partition',default='development');a=p.parse_args()
    if a.mode=='run':
        log=json.loads((STATE/'experiment-log.yaml').read_text()); spec=json.loads((STATE/'spec.yaml').read_text())
        elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(log['run_state']['phase3_started_at'])).total_seconds()
        assert elapsed < spec['stopping']['max_hours']*3600, 'Active optimization cap reached'
        log['run_state'].update(status='running',pending_waits=[dict(kind='attached_process',pid=os.getpid(),run=a.name,result_location=str(STATE/(a.name+'.metrics.json')),on_arrival='Persist CP3 and paired decision before the next experiment')])
        next(x for x in log['hypothesis_backlog'] if x['id']==a.identifier)['status']='running'
        write(STATE/'experiment-log.yaml',log)
        command=[sys.executable,str(ROOT/'benchmarks/official_adk/skill_accuracy.py'),'evaluate','--run',str(STATE/a.name),'--submission',str(a.submission),'--split',str(ROOT/'benchmarks/official_adk/skill_eval/split.json'),'--partition',a.partition,'--repository','/home/kd/Desktop/proj/gemma_swe','--gpu-uuid','GPU-1738707b-dfa6-96df-839a-a291d4272011','--image','sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9','--scoring-mask',str(ROOT/'benchmarks/official_adk/skill_eval/scoring-mask.json'),'--output',str(STATE/(a.name+'.metrics.json'))]
        with (STATE/'logs'/(a.name+'.metrics.stdout')).open('x') as stream: subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    record(a.identifier,a.name,a.submission,a.partition)

if __name__=='__main__':main()
