import ast,hashlib,json,pathlib,shutil,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';q=root/'benchmarks/results/training_perf/gpu_queue'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
path=perf/'research/inference_adk_e2b_api_functional_20261016_v1.json';spec=json.loads(path.read_text());proof=d/'e2b_api_functional_cpu_ready_v1.json';checked=json.loads(proof.read_text())
assert checked['passed'] and checked['spec_sha256']==sha(path) and checked['full_original_prompts']==1501 and checked['canary_examples']==90
assert checked['controller_sha256']==sha(pathlib.Path(spec['campaign_driver']))
job=json.loads((q/'jobs/adk-e2b-32k-uncached-concurrency-native030-20261016-v1/job.json').read_text())
job.update(label='adk-e2b-32k-uncached-api-functional-native030-20261016-v1',timeout_seconds=2400,command=[str(root/'benchmarks/.venv/bin/python'),spec['campaign_driver'],'--spec',str(path),'--output','{output}'],decision=spec['contract']+' Three CPU regressions pass (reduced corpus rejection, partial/duplicate coverage cannot qualify, first loss stops remainder and preserves calls). Full CPU retained-reference admission and actual normalize/Docker boundary checks pass.')
job['source_sha256']={name:hash for name,hash in job['source_sha256'].items() if not name.endswith('inference_adk_e2b_uncached_concurrency_20261016_v1.json')}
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
for p in (*seen,path,proof,perf/'test_inference_adk_e2b_functional.py'):job['source_sha256'][str(p)]=sha(p)
for name,digest in job['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
dest=art/'preparation/e2b_api_functional_v1_job.json';dest.write_text(json.dumps(job,indent=2)+'\n')
subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'enqueue',str(dest)],cwd=root,check=True)
ready=next(p for p in (q/'ready').glob('*.json') if json.loads(p.read_text())['label']==job['label']);ready.rename(ready.with_name('0-a10-'+job['label']+'.json'))
for p in (pathlib.Path('/tmp/prepare_e2b_api_functional_v1.py'),pathlib.Path(__file__),dest):shutil.copyfile(p,d/p.name)
print(json.dumps(dict(admitted=job['label'],after_current_job=state['running'],timeout_seconds=job['timeout_seconds'],gpus=job['gpus'],source_files=len(job['source_sha256']))))
