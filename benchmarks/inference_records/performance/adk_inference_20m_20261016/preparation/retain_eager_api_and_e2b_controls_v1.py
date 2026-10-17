import hashlib,json,pathlib,shutil,subprocess,sys
sys.path.insert(0,'/tmp');from retain_inference_evidence import retain
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';items=[]
for label,folder,phases in [('adk-qwen-32k-native-eager-config-20261016-v1','qwen_native_eager_config_v1',('native_before','native_after')),('adk-qwen-32k-eager-api-matched-native030-20261016-v1','qwen_eager_api_matched_v1',('',)),('adk-e2b-32k-api-batch-control-native030-20261016-v1','e2b_batch_control_v1',('',)),('adk-e2b-32k-api-batch-control-native030-20261016-v2','e2b_batch_control_v2',('',))]:
 job=q/label;assert json.loads((job/'receipt.json').read_text())['exit_code']==0;retain(job,d/folder/'queue')
 for phase in phases:
  run=pathlib.Path(json.loads((job/'worker'/phase/'campaign_location.json').read_text())['directory']);retain(run,d/folder/(phase or 'run'))
  c=json.loads((run/'server_config.json').read_text());relative=run.relative_to(art)/pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working');items.append(dict(name=folder+'_'+(phase or 'run'),relative=str(relative)))
logs=d/'native_server_logs_eager_api_e2b_v1';logs.mkdir(exist_ok=True)
program='''import hashlib,json,pathlib,re
rows=[]
for item in ITEMS:
 source=pathlib.Path('/source')/item['relative'];raw=source.read_bytes();target=pathlib.Path('/out')/(item['name']+'.log')
 if target.exists():assert target.read_bytes()==raw
 else:target.write_bytes(raw)
 lines=[re.sub(r'\\x1b\\[[0-9;]*m','',s)[:1000] for s in raw.decode(errors='replace').splitlines() if 'backend.' in s or 'Enforce eager' in s or 'attention backend' in s]
 rows.append(dict(**item,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),selected_native_lines=lines))
pathlib.Path('/out/manifest.json').write_text(json.dumps(dict(files=rows,scope='Exact five terminal native server logs; CPU-only read-only export. Original sources preserved.'),indent=2)+'\\n');print(json.dumps(rows))
'''.replace('ITEMS',repr(items))
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={art},target=/source,readonly','--mount',f'type=bind,source={logs},target=/out','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
for p in (pathlib.Path(__file__),pathlib.Path('/tmp/audit_qwen_native_eager_config_v1.py'),pathlib.Path('/tmp/audit_qwen_eager_api_matched_v1.py'),pathlib.Path('/tmp/audit_e2b_batch_control_v1.py'),pathlib.Path('/tmp/audit_e2b_batch_control_v2.py')):shutil.copyfile(p,d/'preparation'/p.name)
p=d/'preparation/qwen_eager_api_auditor_source_v1.json';p.write_text(json.dumps(dict(audit_sha256=hashlib.sha256((d/'preparation/qwen_eager_api_matched_closed_audit_v1.json').read_bytes()).hexdigest(),auditor_sha256=hashlib.sha256((d/'preparation/audit_qwen_eager_api_matched_v1.py').read_bytes()).hexdigest(),scope='Final successful CPU auditor source and its immutable audit output. Includes independent whole original modified weight/scale byte hashes and seven-column checkpoint FP64 reconstruction peractualstate.'),indent=2)+'\n')
