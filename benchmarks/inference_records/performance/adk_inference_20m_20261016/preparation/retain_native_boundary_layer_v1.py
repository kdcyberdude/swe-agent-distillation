import hashlib,json,pathlib,shutil,subprocess,sys
sys.path.insert(0,'/tmp')
from retain_inference_evidence import retain
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';items=[]
for suffix,version in [('boundary-snapshot','v1'),('boundary-snapshot','v2'),('boundary-snapshot','v3'),('layer-snapshot','v1')]:
 label=f'adk-qwen-32k-native-{suffix}-20261016-{version}';job=q/label;assert (job/'receipt.json').exists()
 dest=d/(f'qwen_native_{suffix}_{version}_closed');retain(job,dest/'queue')
 for phase in ('native_before','native_after'):
  location=job/'worker'/phase/'campaign_location.json'
  if not location.exists():continue
  run=pathlib.Path(json.loads(location.read_text())['directory']);retain(run,dest/phase)
  c=json.loads((run/'server_config.json').read_text());relative=run.relative_to(art)/pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working')
  items.append(dict(name=f'{suffix}_{version}_{phase}',relative=str(relative)))
logs=d/'native_server_logs_boundary_layer_v1';logs.mkdir(exist_ok=True)
program='''import hashlib,json,pathlib
rows=[]
for item in ITEMS:
 source=pathlib.Path('/source')/item['relative'];raw=source.read_bytes();target=pathlib.Path('/out')/(item['name']+'.log')
 if target.exists():assert target.read_bytes()==raw
 else:target.write_bytes(raw)
 lines=raw.decode(errors='replace').splitlines();rows.append(dict(**item,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),mamba_alignment_lines=[s for s in lines if 'attention block size' in s or 'lcm block sizes' in s]))
pathlib.Path('/out/manifest.json').write_text(json.dumps(dict(files=rows,scope='Exact native server logs from terminal native boundary/layer jobs. Original logs retained; CPU-only read-only export.'),indent=2)+'\\n');print(json.dumps(dict(logs=len(rows))))
'''.replace('ITEMS',repr(items))
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={art},target=/source,readonly','--mount',f'type=bind,source={logs},target=/out','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
for path in (pathlib.Path(__file__),pathlib.Path('/tmp/audit_qwen_native_boundary_v3.py'),pathlib.Path('/tmp/audit_qwen_native_layer_snapshot_v1.py'),art/'preparation/qwen_gdn_installed_source_v1.py'):
 target=d/'preparation'/path.name
 if target.exists():assert target.read_bytes()==path.read_bytes()
 else:shutil.copyfile(path,target)
