from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib,subprocess,os,importlib.util,shutil
root=Path('/home/kd/Desktop/proj/gemma_swe');H=root/'benchmarks/training_perf/research'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((H/n).read_text())
ctrl=H/'baseline32k-unsloth-GRPO-reference-controller-v4.py'
assert sha(ctrl)=='5081cd1d9fd1626785be8408d40b13575f3b9d32fe775bccc9c273ca909238db'
ind=H/'baseline32k-unsloth-GRPO-reference-controller-independent-review-v4.json'
review=read(ind.name);assert review['source_review_passed'] and review['controller']['sha256']==sha(ctrl)
proof=read('baseline32k-unsloth-GRPO-reference-controller-CPUproof-v4.json');assert proof['passed'] and proof['controller_sha256']==sha(ctrl)
assert read('baseline32k-unsloth-output-permission-CPUproof-v5.json')['passed']
old=read('baseline32k-unsloth-GRPO-reference-admitted-v3.json');pins=dict(old['source_sha256'])
for p in [ctrl,ind,H/'baseline32k-unsloth-GRPO-reference-controller-CPUproof-v4.json',H/'baseline32k-unsloth-output-permission-CPUproof-v5.json']:
 pins[str(p)]=sha(p)
for p,s in pins.items():assert sha(p)==s,p
qpath=root/'benchmarks/training_perf/gpu_queue.py';spec=importlib.util.spec_from_file_location('fresh_queue',qpath);q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
queue=json.loads(subprocess.check_output([str(root/'benchmarks/.venv/bin/python'),str(qpath),'status'],text=True,timeout=15))
assert not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs'] and not queue['sensing_error']
with q.reservation(q.LAB,list(range(6))) as fds:
 owners=q.sample(q.LAB);assert not owners['active_lab_jobs']
 assert all(all(p['type']=='G' for p in g['owners']) for g in owners['gpus'].values())
 assert len(fds)==7
 review3=read('baseline32k-unsloth-GRPO-reference-root-review-v3.json');modelstat=[]
 for item in review3['model_payload_reuse_current_stat']:
  st=Path(item['path']).stat();actual=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns];assert actual==item['stat'];modelstat.append(dict(item))
 free=shutil.disk_usage(root).free;assert free>=8*2**30+512*2**20
 mem=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'));assert mem>=65*2**30
 keeper=json.loads(subprocess.check_output(['docker','inspect','gemma-swe-unsloth-cpu-reference-v3'],text=True,timeout=10))[0]
 runtime=read('baseline32k-unsloth-persistent-runtime-v4.json');assert keeper['State']['Running'] and keeper['Id']==runtime['container_id'] and keeper['Mounts']==runtime['mounts']
 start=datetime.fromisoformat(keeper['State']['StartedAt'][:26]+'+00:00');remaining=(start+timedelta(seconds=21600)-datetime.now(timezone.utc)).total_seconds();assert remaining>7200
 code='import os,json,pathlib,hashlib; v=os.statvfs("/env"); r=pathlib.Path("/env/venv/lib/python3.12/site-packages"); print(json.dumps({"shared_quota":v.f_blocks*v.f_frsize,"shared_free":v.f_bavail*v.f_frsize,"cache_exists":pathlib.Path("/env/receipts/reference-v3-cache").exists(),"compat_sha":hashlib.sha256((r/"trl/import_utils.py").read_bytes()).hexdigest(),"data_sha":hashlib.sha256((r/"trl/data_utils.py").read_bytes()).hexdigest(),"installed_metadata_count":len(list(r.glob("*.dist-info")))}))'
 env=json.loads(subprocess.check_output(['docker','exec',keeper['Id'],'/usr/bin/python3','-B','-c',code],text=True,timeout=10));assert env['shared_quota']==12*2**30 and env['shared_free']>2*2**30 and env['installed_metadata_count']==101
 assert env['compat_sha']=='e5dfebbb7869372db172befd5847d756ca373ec0546ac4aa6fbee43713b63fd3' and env['data_sha']=='bd7aef45dd71485bc3dfc414e2aaa737da5a6538ececf095a27ef58ca4f9c9e7'
 owner='baseline32k-unsloth-GRPO-reference-v4';assert not (root/'benchmarks/results/training_perf'/owner).exists()
 rr=dict(schema='baseline32k_unsloth_stock100_actual_root_review_v4',source_review_passed=True,root_authorized_once=True,checked_UTC=datetime.now(timezone.utc).isoformat(),reviewed_source_sha256=pins,fresh_queue=queue,fresh_GPU_owners=owners,all7_locks_available=True,hardware_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),model_payload_reuse_current_stat=modelstat,free_disk_bytes=free,host_MemAvailable_bytes=mem,isolated_environment_cache=env,keeper_id=keeper['Id'],keeper_remaining_seconds=remaining,decision=old['decision'],runtime_cost=old['root_only_runtime'],GPU_launches=0,numerical_training_convergence_or_sustained_MFU_qualified=False,permission_fix='Explicitprivate0770 output/work pluscontainergroup-addhostGID1000; originalworker3 andalltrainingmath unchanged; actualnoGPUstrictumaskCPUproof5 passed.',retained_failed_attempt=str(root/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-unsloth-GRPO-reference-v3/receipt.json'),root_compile_cache_scope=review3['root_compile_cache_scope'])
 rp=H/'baseline32k-unsloth-GRPO-reference-root-review-v4.json';rp.write_text(json.dumps(rr,indent=2)+'\n')
 ap=dict(old);ap.update(schema='baseline32k_unsloth_GRPO_reference_admitted_v4',created_UTC=rr['checked_UTC'],queue_label=owner,status='ADMITTED_ONCE_MATCHED_STOCK100_RETRY',source_sha256=pins,root_review={'path':str(rp),'sha256':sha(rp)},controller={'path':str(ctrl),'sha256':sha(ctrl)},retry_of=rr['retained_failed_attempt'],permission_contract=rr['permission_fix'])
 app=H/'baseline32k-unsloth-GRPO-reference-admitted-v4.json';app.write_text(json.dumps(ap,indent=2)+'\n')
 manifest=read('baseline32k-unsloth-GRPO-reference-manifest-v3.json');manifest.update(label=owner,command=[str(root/'benchmarks/.venv/bin/python'),str(ctrl),'--run','--output','{output}'],source_sha256=dict(pins,**{str(rp):sha(rp),str(app):sha(app)}))
 mp=H/'baseline32k-unsloth-GRPO-reference-manifest-v4.json';mp.write_text(json.dumps(manifest,indent=2)+'\n');q.validate(manifest)
 print(json.dumps({'passed':True,'manifest':str(mp),'pins':len(manifest['source_sha256']),'keeper_remaining_seconds':remaining,'free_disk_bytes':free,'owners':'graphics_only','all7_locks_available':True,'GPU_experiments_admitted':0}))
