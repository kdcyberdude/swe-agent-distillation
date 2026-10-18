"""Retain completed CPU diagnostics without changing original receipts."""
from pathlib import Path
import hashlib,json,shutil
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[3]
QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for label,target in [('adk-e2b-qat-native-v40-launch-thread-scopes-readout-CPU-20261017-v52','runs_launch_gap_v52'),('adk-e2b-qat-native-ngram-offline-acceptance-CPU-20261017-v53','runs_ngram_oracle_v53')]:
 job=QUEUE/label;manifest,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
 assert receipt['exit_code']==0 and not receipt['timed_out'] and manifest['source_sha256']==launch['source_sha256']
 assert all(sha(job/'sources'/h)==h for h in manifest['source_sha256'].values())
 dst=BASE/target;dst.mkdir(exist_ok=False)
 for n in ('job.json','launch.json','receipt.json','log.txt'):shutil.copyfile(job/n,dst/n)
 shutil.copytree(job/'sources',dst/'source_snapshots');shutil.copytree(job/'worker',dst/'worker')
 audit=dict(source_pins_verified=len(manifest['source_sha256']),whole_job_seconds=receipt['wall_seconds'])
 r=read(job/'worker/readout.json')
 if target.endswith('v52'):
  old=read(BASE/'preparation/launch_gap_v49_readout.json')
  for a,b in zip(old['per_gpu'],r['per_gpu'],strict=True):
   assert {k:v for k,v in a.items() if k!='largest_gaps'}=={k:v for k,v in b.items() if k!='largest_gaps'}
  audit['original_V49_numeric_attribution_unchanged']=True
  audit['finding']='Largest400-600ms activity gaps overlap only roughly0.4-0.6ms of the next execute user scope. Copy/to operators are tens of microseconds. Thus they do not identify a long PyTorch operator as the root cause; scheduling/application/I/O/profiler work outside those scopes remains unresolved. No CPU-isolation change is applied.'
  shutil.copyfile(job/'worker/readout.json',BASE/'preparation/launch_gap_scopes_v52_readout.json')
 else:
  assert r['native_function_controls_passed']==3 and sum(x['items'] for x in r['cohorts'].values())==1501
  total=sum(x['baseline_decode_passes'] for x in r['cohorts'].values());modeled=sum(x['modeled_decode_passes'] for x in r['cohorts'].values())
  audit.update(cohorts=r['cohorts'],pooled_target_tokens_per_modeled_decode_pass=total/modeled,scope=r['scope'],decision='Modest conditional gain on this functional mixture: about1.40 target decode tokens/pass,1.35 math/1.83 code. No full ADK speculative run is justified from this alone. Actual ADK token coverage/compatibility and accepted-prefix work accounting remain necessary; no new model calls or quality claim.')
  shutil.copyfile(job/'worker/readout.json',BASE/'preparation/ngram_offline_v53/readout.json')
 (dst/'closed_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 print(label,audit['source_pins_verified'],receipt['wall_seconds'])
