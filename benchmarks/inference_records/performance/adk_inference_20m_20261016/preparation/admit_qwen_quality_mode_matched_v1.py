import ast,hashlib,json,pathlib,shutil,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');queue=root/'benchmarks/results/training_perf/gpu_queue';sys.path.insert(0,str(perf))
import inference_adk_qwen_quality_mode_matched as policy
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text());path=perf/'research/inference_adk_qwen_quality_mode_api_matched_20261016_v1.json';spec=read(path);proof=d/'qwen_quality_mode_api_matched_controller_CPU_v1.json';checked=read(proof)
assert checked['passed'] and checked['CPU_regression_cases']==13 and checked['spec_sha256']==sha(path) and checked['driver_sha256']==sha(pathlib.Path(spec['campaign_driver']));policy.contract(spec)
state=json.loads(subprocess.check_output([str(root/'benchmarks/.venv/bin/python'),str(perf/'gpu_queue.py'),'status'],text=True));assert not state['sensing_error'] and state['excluded_indices']==[6]
for label in state['running']+state['pending']:
 if label.startswith('adk-'):
  for p,h in read(queue/'jobs'/label/'job.json')['source_sha256'].items():assert sha(pathlib.Path(p))==h,p
job=read(queue/'jobs/adk-qwen-32k-eager-api-matched-native030-20261016-v1/job.json')
job.update(label='adk-qwen-32k-quality-mode-api-matched-native030-20261016-v1',timeout_seconds=1800,command=[str(root/'benchmarks/.venv/bin/python'),spec['campaign_driver'],'--spec',str(path),'--output','{output}'],decision=spec['contract']);assert job['gpus']==list(range(6)) and job['cpu_threads']==22 and job['max_ram_gib']==195
pending=[pathlib.Path(spec['campaign_driver'])];seen=set()
while pending:
 p=pending.pop()
 if p in seen:continue
 seen.add(p)
 for node in ast.walk(ast.parse(p.read_text())):
  names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
  for name in names:
   module=perf/(name.split('.')[0]+'.py')
   if module.exists():pending.append(module)
helper=d/pathlib.Path(__file__).name;shutil.copyfile(pathlib.Path(__file__),helper)
for p in [*seen,path,proof,pathlib.Path(spec['quality_spec']),perf/'test_inference_adk_qwen_quality_mode_matched.py',d/'prepare_qwen_quality_mode_matched_v3.py',d/'qwen_quality_mode_CLI_CPU_v3.log',helper]:job['source_sha256'][str(p)]=sha(p)
for p,h in job['source_sha256'].items():assert sha(pathlib.Path(p))==h,p
target=art/'preparation/qwen_quality_mode_api_matched_v1_job.json';target.write_text(json.dumps(job,indent=2)+'\n')
subprocess.run([str(root/'benchmarks/.venv/bin/python'),str(perf/'gpu_queue.py'),'enqueue',str(target)],check=True)
ready=next(p for p in (queue/'ready').glob('*.json') if read(p)['label']==job['label']);ready.rename(ready.with_name('0-a28-zzz-qwen-quality-mode-'+job['label']+'.json'));shutil.copyfile(target,d/target.name)
print(json.dumps(dict(admitted=job['label'],source_pins=len(job['source_sha256']),current_running=state['running'],priority='After current31B and pendingE2B known-loss canary; beforeQwen08. Existing fullquality continuation unchanged.',GPU6_excluded=True,timeout_seconds=1800)))
