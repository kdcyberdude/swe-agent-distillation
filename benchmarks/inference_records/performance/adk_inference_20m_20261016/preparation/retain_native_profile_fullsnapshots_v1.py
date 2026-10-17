import json,pathlib,shutil,subprocess,sys
sys.path.insert(0,'/tmp');from retain_inference_evidence import retain
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';items=[]
for label,folder,phases in [('adk-qwen-32k-native-profile-screen-20261016-v1','qwen_native_profile_v1',('',)),('adk-qwen-32k-native-fingerprint-20261016-v1','qwen_native_fingerprint_v1',('native_before','native_after')),('adk-qwen-32k-native-gdn-all-20261016-v1','qwen_native_gdn_all_v1',('native_before','native_after'))]:
 job=q/label;assert json.loads((job/'receipt.json').read_text())['exit_code']==0;retain(job,d/folder/'queue')
 for phase in phases:
  run=pathlib.Path(json.loads((job/'worker'/phase/'campaign_location.json').read_text())['directory']);retain(run,d/folder/(phase or 'run'))
  c=json.loads((run/'server_config.json').read_text());relative=run.relative_to(art)/pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working');items.append(dict(name=folder+'_'+(phase or 'run'),relative=str(relative)))
logs=d/'native_server_logs_profile_fullsnapshots_v1';logs.mkdir(exist_ok=True)
program='''import hashlib,json,pathlib
rows=[]
for item in ITEMS:
 source=pathlib.Path('/source')/item['relative'];raw=source.read_bytes();target=pathlib.Path('/out')/(item['name']+'.log')
 if target.exists():assert target.read_bytes()==raw
 else:target.write_bytes(raw)
 rows.append(dict(**item,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
pathlib.Path('/out/manifest.json').write_text(json.dumps(dict(files=rows,scope='Exact native server logs from five closed profile/full-fingerprint/all-GDN phases. CPU-only read-only export, originals preserved.'),indent=2)+'\\n');print(json.dumps(dict(logs=len(rows))))
'''.replace('ITEMS',repr(items))
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={art},target=/source,readonly','--mount',f'type=bind,source={logs},target=/out','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
for p in (pathlib.Path(__file__),pathlib.Path('/tmp/audit_qwen_native_fingerprint_v1.py'),pathlib.Path('/tmp/audit_qwen_native_gdn_all_v1.py'),pathlib.Path('/tmp/audit_qwen_native_gdn_all_tensors_v1.py'),pathlib.Path('/tmp/test_qwen_gdn_warp_guard_cpu_v1.py')):shutil.copyfile(p,d/'preparation'/p.name)
