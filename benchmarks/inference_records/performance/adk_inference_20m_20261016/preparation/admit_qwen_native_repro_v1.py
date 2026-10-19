import hashlib,json,pathlib,shutil,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');q=root/'benchmarks/results/training_perf/gpu_queue'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
path=perf/'research/inference_adk_qwen_native_repro_20261016_v1.json';spec=json.loads(path.read_text())
proofs=[]
for name in ('qwen_native_repro_controller_cpu_v1.json','qwen_native_repro_vllm_config_cpu_v1.json'):
    source=art/'preparation'/name;target=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'/name
    if target.exists():assert sha(target)==sha(source)
    else:shutil.copyfile(source,target)
    proofs.append(target)
for p in proofs:assert json.loads(p.read_text())['passed']
assert json.loads(proofs[0].read_text())['spec_sha256']==sha(path)
old=json.loads((q/'jobs/adk-qwen-32k-production-matched-native030-20261016-v1/job.json').read_text())
job={k:v for k,v in old.items() if k not in ('label','command','source_sha256','decision')}
job.update(label='adk-qwen-32k-native-first-token-repro-20261016-v1',command=[str(root/'benchmarks/.venv/bin/python'),spec['campaign_driver'],'--spec',str(path),'--output','{output}'],source_sha256={},decision=spec['contract']+' Two CPU regressions pass. Actual frozen normalizer/Docker argv and actual vLLM CompilationConfig checked without GPU startup.')
job['source_sha256']={name:digest for name,digest in old['source_sha256'].items() if 'inference_adk_qwen_production_matched_20261016_v1.json' not in name}
for p in [path,pathlib.Path(spec['campaign_driver']),perf/'test_inference_adk_qwen_native_repro.py',*proofs]:job['source_sha256'][str(p)]=sha(p)
for name,digest in job['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
dest=art/'preparation/qwen_native_first_token_repro_v1_admitted_job.json';dest.write_text(json.dumps(job,indent=2)+'\n')
subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'enqueue',str(dest)],cwd=root,check=True)
ready=next(p for p in (q/'ready').glob('*.json') if json.loads(p.read_text())['label']==job['label']);ready.rename(ready.with_name('0-a09-'+job['label']+'.json'))
print(json.dumps(dict(admitted=job['label'],after_current_job=state['running'],timeout_seconds=job['timeout_seconds'],gpus=job['gpus'])))
