import hashlib,json,pathlib,shutil,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';sys.path.insert(0,str(perf));from gpu_queue import validate
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';specpath=perf/'research/inference_e2b_offline_control_20261016_v1.json';spec=json.loads(specpath.read_text());proof=d/'e2b_offline_control_CPU_v1.json';p=json.loads(proof.read_text());assert p['passed'] and p['spec_sha256']==sha(specpath) and p['worker_sha256']==sha(perf/'inference_e2b_offline_control.py')
base=json.loads((root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-api-batch-control-native030-20261016-v2/job.json').read_text());sources=dict(base['source_sha256'])
for path in [specpath,proof,perf/'inference_e2b_offline_control.py',perf/'test_inference_e2b_offline_control.py',d/'e2b_host_image_build_comparison_CPU_v1.json',d/'e2b_batch_control_closed_audit_v2.json']:
 sources[str(path)]=sha(path)
for original in [pathlib.Path(__file__),pathlib.Path('/tmp/test_e2b_offline_control_CPU_v1.py'),pathlib.Path('/tmp/prepare_e2b_offline_control_v1.py')]:
 target=d/original.name;shutil.copyfile(original,target);sources[str(target)]=sha(target)
inputcopy=d/'e2b_offline_control_input_v1.json';shutil.copyfile(spec['input'],inputcopy);sources[str(inputcopy)]=sha(inputcopy)
job=dict(label='adk-e2b-32k-offline-companion-control-native030-20261016-v1',kind='performance',command=[str(root/'benchmarks/.venv/bin/python'),str(perf/'inference_e2b_offline_control.py'),'run','--spec',str(specpath),'--output','{output}'],gpus=list(range(6)),cpu_threads=22,max_ram_gib=195,worker_threads=1,timeout_seconds=600,source_sha256=sources,decision=spec['contract']+' CheaperCPUcomparisonshowscurrentTorchruntime/git/CUDA and5relevantvLLMfilesidentical, metadataonlylabeldiffers. Historicalhostsitepackagesnotpinned; bothcompiled/eagerAPIcontrols stillfail408. Nativeoffline6case12responsecontrol isneededbeforeanyexpensive1501retry. Onlyphysical0compute, all0–5reserved; startaftercurrentQwenqualitylease. Originalfullcorpuscoverage/seeds/caps unchanged.')
validate(job);state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
manifest=art/'preparation/e2b_offline_companion_control_job_v1.json';manifest.write_text(json.dumps(job,indent=2)+'\n');shutil.copyfile(manifest,d/manifest.name)
result=subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'enqueue',str(manifest)],cwd=root,capture_output=True,text=True,check=True)
ready=next(p for p in (root/'benchmarks/results/training_perf/gpu_queue/ready').glob('*.json') if json.loads(p.read_text())['label']==job['label']);ready.rename(ready.with_name('0-a26-'+job['label']+'.json'))
print(json.dumps(dict(admitted=job['label'],after_current_lease=state['running'],source_files=len(sources),queue_timeout_seconds=600)))
