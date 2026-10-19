import ast,hashlib,json,pathlib,shutil,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';q=root/'benchmarks/results/training_perf/gpu_queue';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
path=perf/'research/inference_adk_31b_pair_screen_20261016_v1.json';spec=json.loads(path.read_text());proofs=[d/'31b_pair_controller_cpu_v1.json',d/'31b_pair_actual_serve_cpu_v1.json']
for p in proofs:assert json.loads(p.read_text())['passed']
assert json.loads(proofs[0].read_text())['spec_sha256']==sha(path) and json.loads(proofs[1].read_text())['runtime_sha256']==sha(pathlib.Path(spec['prepared'])/'runtime.py')
job=json.loads((q/'jobs/adk-31b-32k-native-layout-screen-20261016-v3/job.json').read_text());job.update(label='adk-31b-32k-native-pair-screen-20261016-v1',timeout_seconds=600,
 command=[str(root/'benchmarks/.venv/bin/python'),spec['campaign_driver'],'--spec',str(path),'--output','{output}'],decision=spec['contract'])
job['source_sha256']={p:h for p,h in job['source_sha256'].items() if not p.endswith('inference_adk_31b_layout_screen_20261016_v3.json')}
pending=[pathlib.Path(spec['campaign_driver'])];seen=set()
while pending:
 p=pending.pop()
 if p in seen:continue
 seen.add(p)
 for node in ast.walk(ast.parse(p.read_text())):
  names=([a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
  for name in names:
   module=perf/(name.split('.')[0]+'.py')
   if module.exists():pending.append(module)
for p in (*seen,path,*proofs):job['source_sha256'][str(p)]=sha(p)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;target=d/'31b_pair_runtime_sources_v1'/name;target.parent.mkdir(parents=True,exist_ok=True);assert sha(source)==digest
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
 job['source_sha256'][str(target)]=digest
for name,digest in job['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
dest=art/'preparation/31b_pair_screen_v1_job.json';dest.write_text(json.dumps(job,indent=2)+'\n')
subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'enqueue',str(dest)],cwd=root,check=True)
ready=next(p for p in (q/'ready').glob('*.json') if json.loads(p.read_text())['label']==job['label']);ready.rename(ready.with_name('0-a17-'+job['label']+'.json'))
for p in (pathlib.Path(__file__),dest):shutil.copyfile(p,d/p.name)
print(json.dumps(dict(admitted=job['label'],after_current_job=state['running'],timeout_seconds=job['timeout_seconds'],gpus=job['gpus'],source_files=len(job['source_sha256']))))
