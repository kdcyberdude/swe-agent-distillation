"""Run independent per-shard exact checks concurrently, then check global splits."""
import hashlib,json,os,subprocess,sys,time
from collections import Counter
from pathlib import Path
root=Path('/alex/gemma_swe_artifacts/e4b_competition_sft_20261108')
sys.path.insert(0,str(root/'next-run-sources/e4b-reasoning-v5-2ep-20261108-r1'))
from e4b_compaction_lora import cohorts
py='/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python'
uv=['/home/kd/.local/bin/uv','run','--offline','--no-project','--python',py,'python']
data=Path(sys.argv[1]);screen=len(sys.argv)>2 and sys.argv[2]=='screen'
directories=[data] if (data/'train').exists() else sorted(data.glob('shard-*'))
assert 1<=len(directories)<=4
started=time.time();children=[];logs=[]
for i,directory in enumerate(directories):
 log=(data/('quality-worker-'+str(i)+'.log')).open('w');logs.append(log)
 children.append(subprocess.Popen(uv+[str(root/'qualify_dataset_v5.py'),str(directory),'screen-shard' if screen else 'shard'],stdout=log,stderr=subprocess.STDOUT))
codes=[child.wait() for child in children]
for log in logs:log.close()
assert not any(codes),codes
reports=[json.loads((directory/'shard-quality.json').read_text()) for directory in directories]
assert all(r['status']=='passed' for r in reports)
keys=[k for r in reports for k in r['episode_sha256']];assert len(keys)==len(set(keys))
assert len(keys)==(20 if screen else 2700)
train,validation,inputs=cohorts(data)
stats={};statuses={};failures={}
for split,rows in [('train',train),('validation',validation)]:
 q=dict(tasks=len({r['source']['instance_id'] for r in rows}),windows=len(rows),kinds=Counter(r['kind'] for r in rows),teachers=Counter(r['source']['teacher'] for r in rows),families=Counter(r['axes']['family'] for r in rows),input_tokens=sum(r['token_count'] for r in rows),target_tokens=sum(r['target_tokens'] for r in rows),max_tokens=max(r['token_count'] for r in rows),max_input_tokens=max(r['loss_start'] for r in rows),max_target_tokens=max(r['target_tokens'] for r in rows))
 assert q['windows']==sum(r['cohorts'][split]['windows'] for r in reports)
 expected={}
 for directory,r in zip(directories,reports):
  prefix='' if directory==data else directory.name+'/'
  expected.update({prefix+k:v for k,v in r['input_sha256'][split].items()})
 assert inputs[split]==expected
 if not screen:
  assert q['tasks']>=(1000 if split=='train' else 100)
  teachers=set();families=set()
  for e in map(json.loads,(root/'corpus-v1'/(split+'.jsonl')).open()):teachers.add(e['source']['teacher']);families.add(e['axes']['family'])
  assert set(q['teachers'])==teachers and set(q['families'])==families
 stats[split]=q
 statuses[split]=sum((Counter(r['statuses'][split]) for r in reports),Counter())
 failures[split]=sum((Counter(r['quarantine_reasons'][split]) for r in reports),Counter())
if screen:assert sum(s['complete'] for s in statuses.values())>=16
curation=data/'curation-report.json'
report=dict(status='passed',data=str(data),screen=screen,cohorts=stats,input_sha256=inputs,statuses=statuses,quarantine_reasons=failures,checked_episodes=len(keys),checks=dict(exact_windows=sum(r['checks']['exact_windows'] for r in reports)),curation_report_sha256=hashlib.sha256(curation.read_bytes()).hexdigest(),shard_report_sha256={str((d/'shard-quality.json').relative_to(data)):hashlib.sha256((d/'shard-quality.json').read_bytes()).hexdigest() for d in directories},started=started,elapsed_seconds=time.time()-started,limitations=reports[0]['limitations'])
output=data/('parallel-screen-quality.json' if screen else 'training-admission.json');temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(output)
print(json.dumps(dict(status='passed',cohorts=stats,statuses=statuses,elapsed_seconds=report['elapsed_seconds'])),flush=True)
