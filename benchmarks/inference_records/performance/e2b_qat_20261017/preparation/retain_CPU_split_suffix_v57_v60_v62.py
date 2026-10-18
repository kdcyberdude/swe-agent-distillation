"""Retain closed CPU split and suffix-cache evidence; leave build binaries on Alex."""
from pathlib import Path
import hashlib,json,shutil
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[3];QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def archive(label,dst):
 job=QUEUE/label;manifest=read(job/'job.json');launch=read(job/'launch.json');receipt=read(job/'receipt.json')
 assert receipt['exit_code']==0 and not receipt['timed_out'] and manifest['source_sha256']==launch['source_sha256']
 assert all(sha(job/'sources'/h)==h for h in manifest['source_sha256'].values())
 dst.mkdir(parents=True,exist_ok=False)
 for n in ('job.json','launch.json','receipt.json','log.txt'):shutil.copyfile(job/n,dst/n)
 shutil.copytree(job/'sources',dst/'source_snapshots')
 return job,dict(source_pins_verified=len(manifest['source_sha256']),whole_job_seconds=receipt['wall_seconds'])
p=BASE/'preparation/native_cpu12_server12_actor_b128_profile100_w240_m120_v57';audit=read(p/'closed_audit.json');target=BASE/'runs_native_cpu12_server12_actor_b128_profile100_w240_m120_v57'/Path(audit['run']).name
for n in ('closed_audit.json','kernel_breakdown.json'):shutil.copyfile(p/n,target/n)
job,meta=archive('adk-e2b-qat-native-cpu12-split-v57-profile-readout-CPU-20261017-v62',BASE/'runs_CPU_split_profile_v62')
shutil.copyfile(p/'kernel_breakdown.json',BASE/'runs_CPU_split_profile_v62/kernel_breakdown.json')
(BASE/'runs_CPU_split_profile_v62/closed_audit.json').write_text(json.dumps(meta,indent=2)+'\n')
label='adk-e2b-qat-native-suffix-offline-acceptance-CPU-20261017-v60';target=BASE/'runs_suffix_oracle_v60';job,meta=archive(label,target)
for n in ('launch.json','build_commands.json','build.log','CPU_controls.json','readout.json','operation.log'):shutil.copyfile(job/'worker'/n,target/('worker_'+n))
r=read(job/'worker/readout.json');assert r['CPU_controls_passed']==3 and not r['torch_imported']
assert sum(c['items'] for c in r['cohorts'].values())==1501
assert all(c['baseline_decode_passes']==c['accepted_draft_tokens']+c['modeled_decode_passes']-c['terminal_bonus_omitted'] for c in r['cohorts'].values())
module=job/'worker/module_only';files={str(p.relative_to(module)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in module.rglob('*') if p.is_file()}
assert not any('.dist-info' in p for p in files)
extension=next(module.rglob('_C*.so'));assert sha(extension)==r['extension_sha256']
meta.update(module_files=files,module_directory=str(module),cohorts=r['cohorts'],
 pooled_conditional_tokens_per_decode_pass=sum(c['baseline_decode_passes'] for c in r['cohorts'].values())/sum(c['modeled_decode_passes'] for c in r['cohorts'].values()),
 scope=r['scope'],decision='Retain the suffix-only CPU component for a later compatibility screen. Functional code matches2.11 target tokens/pass; pooled1.57. Need actual ADK token evidence, native GPU compatibility/rejection checks, and accepted-prefix FLOP accounting before any speculative MFU or accuracy claim. No plugin installed into serving.')
(target/'closed_audit.json').write_text(json.dumps(meta,indent=2)+'\n')
shutil.copyfile(job/'worker/readout.json',BASE/'preparation/suffix_offline_v60/readout.json')
# Preserve the withdrawn job's exact source bytes, not its now-edited live path.
label='adk-e2b-qat-native-suffix-offline-acceptance-CPU-20261017-v59';job=QUEUE/label;assert not(job/'launch.json').exists()
target=BASE/'withdrawn_suffix_v59';target.mkdir()
shutil.copyfile(job/'job.json',target/'job.json');shutil.copytree(job/'sources',target/'source_snapshots');shutil.copyfile(BASE/'preparation/suffix_offline_v59/withdrawn_before_launch.json',target/'withdrawal.json')
print('V57 independent closure',audit['source_pins_verified'],audit['hardware_artifacts_verified'],audit['verified_affinity'])
print('V60 CPU module only',meta['source_pins_verified'],meta['whole_job_seconds'],meta['pooled_conditional_tokens_per_decode_pass'])
