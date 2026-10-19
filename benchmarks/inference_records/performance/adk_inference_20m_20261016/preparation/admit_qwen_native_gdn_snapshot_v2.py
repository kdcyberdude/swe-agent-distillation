import ast,hashlib,json,pathlib,shutil,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';q=root/'benchmarks/results/training_perf/gpu_queue';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
path=perf/'research/inference_adk_qwen_native_gdn_snapshot_20261016_v2.json';spec=json.loads(path.read_text());proofs=[d/'qwen_native_gdn_snapshot_controller_cpu_v2.json',d/'qwen_native_gdn_snapshot_worker_cpu_v2.json']
proofs.append(d/'qwen_native_gdn_export_real_tensor_cpu_v2.json')
for p in proofs:assert json.loads(p.read_text())['passed']
assert json.loads(proofs[0].read_text())['spec_sha256']==sha(path) and json.loads(proofs[1].read_text())['worker_sha256']==sha(perf/'inference_qwen_native_gdn_snapshot_worker_v2.py')
job=json.loads((q/'jobs/adk-qwen-32k-native-first-token-repro-20261016-v1/job.json').read_text());job.update(label='adk-qwen-32k-native-gdn-snapshot-20261016-v2',timeout_seconds=1500,
 command=[str(root/'benchmarks/.venv/bin/python'),spec['campaign_driver'],'--spec',str(path),'--output','{output}'],decision=spec['contract'])
job['source_sha256']={p:h for p,h in job['source_sha256'].items() if not p.endswith('inference_adk_qwen_native_repro_20261016_v1.json')}
pending=[pathlib.Path(spec['campaign_driver']),perf/'inference_qwen_native_gdn_snapshot_worker_v2.py'];seen=set()
while pending:
 p=pending.pop()
 if p in seen:continue
 seen.add(p)
 for node in ast.walk(ast.parse(p.read_text())):
  names=([a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
  for name in names:
   module=perf/(name.split('.')[0]+'.py')
   if module.exists():pending.append(module)
for p in (*seen,path,*proofs,perf/'test_inference_adk_qwen_native_snapshot_v3.py',d/'qwen_native_boundary_identity_correction_v1.json',d/'qwen_native_head_checkpoint_audit_v1.json',d/'qwen_native_compile_cache_seed_cpu_v1.json',d/'qwen_native_boundary_closed_audit_v3.json',d/'qwen_native_layer_closed_audit_v1.json',perf/'inference_qwen_native_snapshot_worker_v3.py',perf/'test_inference_adk_qwen_native_snapshot_v2.py'):job['source_sha256'][str(p)]=sha(p)
for name,digest in job['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
dest=art/'preparation/qwen_native_gdn_snapshot_v2_job.json';dest.write_text(json.dumps(job,indent=2)+'\n')
subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'enqueue',str(dest)],cwd=root,check=True)
ready=next(p for p in (q/'ready').glob('*.json') if json.loads(p.read_text())['label']==job['label']);ready.rename(ready.with_name('0-a16-'+job['label']+'.json'))
for p in (pathlib.Path('/tmp/prepare_qwen_native_gdn_snapshot_v2.py'),pathlib.Path('/tmp/test_qwen_native_gdn_snapshot_cpu_v2.py'),pathlib.Path(__file__),dest):shutil.copyfile(p,d/p.name)
print(json.dumps(dict(admitted=job['label'],after_current_job=state['running'],timeout_seconds=job['timeout_seconds'],gpus=job['gpus'],source_files=len(job['source_sha256']))))
