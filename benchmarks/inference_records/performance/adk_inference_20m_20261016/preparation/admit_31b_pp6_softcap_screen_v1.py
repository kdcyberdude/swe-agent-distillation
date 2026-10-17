import hashlib,json,pathlib,shutil,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';q=root/'benchmarks/results/training_perf/gpu_queue';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf));from gpu_queue import validate
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();specpath=perf/'research/inference_adk_31b_pp6_softcap_screen_20261017_v1.json';spec=read(specpath);proof=d/'31b_pp6_softcap_screen_controller_CPU_v2.json';cpu=read(proof)
assert cpu['passed'] and cpu['CPU_regression_cases']==9 and cpu['spec_sha256']==sha(specpath) and cpu['driver_sha256']==sha(pathlib.Path(spec['campaign_driver']))
sources=dict(read(q/'jobs/adk-31b-32k-qualified-native10m-native030-20261017-v1/job.json')['source_sha256'])
for path in [specpath,proof,perf/'inference_adk_31b_pp6_softcap_screen.py',perf/'test_inference_adk_31b_pp6_softcap_screen.py',perf/'inference_adk_mirage_campaign_10m.py',perf/'inference_mirage_softcap_pp6_worker.py',perf/'inference_mirage_softcap_adk_worker.py',perf/'inference_mirage_softcap.py',perf/'test_inference_mirage_softcap_pp6_worker.py',d/'31b_pp6_softcap_runtime_v1_UNADMITTED.json',d/'31b_pp6_softcap_worker_CPU_v1.json',d/'31b_qualified_native10m_closed_audit_v1.json',d.parent/'ten_minute/readout10_31b_qualified_native_v1.json']:
 sources[str(path)]=sha(path)
for path in [pathlib.Path(__file__),pathlib.Path('/tmp/prepare_31b_pp6_softcap_screen_v2.py')]:
 target=d/path.name
 if target.exists():assert sha(target)==sha(path)
 else:shutil.copyfile(path,target)
 sources[str(target)]=sha(target)
for path,digest in sources.items():assert sha(pathlib.Path(path))==digest,path
job=dict(label='adk-31b-32k-pp6-softcap-screen-native030-20261017-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=1200,command=[str(root/'benchmarks/.venv/bin/python'),spec['campaign_driver'],'--spec',str(specpath),'--output','{output}'],source_sha256=sources,decision=spec['contract'])
validate(job);state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error'] and job['label'] not in state['running']+state['pending'] and not (q/'jobs'/job['label']).exists()
manifest=art/'preparation/31b_pp6_softcap_screen_v1_job.json';manifest.write_text(json.dumps(job,indent=2)+'\n');shutil.copyfile(manifest,d/manifest.name)
subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python',str(perf/'gpu_queue.py'),'enqueue',str(manifest)],cwd=root,capture_output=True,text=True,check=True)
ready=next(p for p in (q/'ready').glob('*.json') if read(p)['label']==job['label']);ready.rename(ready.with_name('0-a28-zzi-31b-pp6-softcap-'+job['label']+'.json'))
audit_label='adk-qwen-32k-functional-audit-shard08-20261016-v1';audits=[p for p in (q/'ready').glob('*.json') if read(p)['label']==audit_label]
if audits:
 assert len(audits)==1;audits[0].rename(audits[0].with_name('0-a27-qwen08-audit-before-31b-softcap-'+audit_label+'.json'))
print(json.dumps(dict(admitted=job['label'],running_at_admission=state['running'],source_files=len(sources),timeout_seconds=1200,maximum_responses=57,predecessor_Qwen08_CPU_audit_priority_preserved=bool(audits),full_candidate_quality_qualified=False)))
