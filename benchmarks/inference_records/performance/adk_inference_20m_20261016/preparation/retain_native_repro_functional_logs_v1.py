import json,pathlib,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');q=root/'benchmarks/results/training_perf/gpu_queue/jobs';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/native_server_logs_repro_functional_v1';d.mkdir(exist_ok=False);items=[]
for label,phases in [('adk-qwen-32k-native-first-token-repro-20261016-v1',('production','uncached','compiled_no_graphs')),('adk-e2b-32k-uncached-api-functional-native030-20261016-v1',('',))]:
 assert (q/label/'receipt.json').exists()
 for phase in phases:
  run=pathlib.Path(json.loads((q/label/'worker'/phase/'campaign_location.json').read_text())['directory']);c=json.loads((run/'server_config.json').read_text());relative=run.relative_to(art)/pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working');assert relative.parts[-2]=='tmp' and relative.name.startswith('inference_server_')
  items.append(dict(name=phase or 'e2b_api_functional',relative=str(relative)))
program='''import hashlib,json,pathlib
rows=[]
for item in ITEMS:
 source=pathlib.Path('/source')/item['relative'];raw=source.read_bytes();(pathlib.Path('/out')/(item['name']+'.log')).write_bytes(raw);text=raw.decode(errors='replace')
 rows.append(dict(**item,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),prefix_on='enable_prefix_caching=True' in text,prefix_off='enable_prefix_caching=False' in text,cudagraph_NONE='CUDAGraphMode.NONE' in text,graph_capture_started='Capturing CUDA graphs' in text))
pathlib.Path('/out/manifest.json').write_text(json.dumps(dict(files=rows,scope='Exact named native logs from four closed phases; CPU read-only export. Original logs preserved.'),indent=2)+'\\n');print(json.dumps(rows))
'''.replace('ITEMS',repr(items))
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={art},target=/source,readonly','--mount',f'type=bind,source={d},target=/out','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
