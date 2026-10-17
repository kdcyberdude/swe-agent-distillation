import hashlib,json,pathlib,shutil,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';q=root/'benchmarks/results/training_perf/gpu_queue';prep=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf));from gpu_queue import validate
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();specpath=perf/'research/inference_e2b_native_state_control_20261017_v2.json';spec=read(specpath);proofpath=prep/'e2b_native_state_control_CPU_v2.json';proof=read(proofpath)
assert proof['passed'] and proof['controller_CPU_cases']==8 and proof['read_only_state_CPU_cases']==10 and proof['actual_image_import_and_original_input_passed'] and proof['actual_full_controller_Docker_boundary_passed'] and proof['spec_sha256']==sha(specpath)
sources=dict(read(q/'jobs/adk-e2b-32k-offline-batch85-control-native030-20261016-v1/job.json')['source_sha256'])
for name,digest in proof['source_sha256'].items():
 source=pathlib.Path(name);assert sha(source)==digest
 if source.is_relative_to(root):target=source
 elif source.parent==pathlib.Path(spec['bundle']):target=prep/'e2b_native_state_control_inputs_v2'/source.name
 elif source==pathlib.Path(spec['cache_seed'])/'manifest.json':target=prep/'e2b_closed_native_compile_cache_manifest_v1.json'
 elif source.parent==pathlib.Path('/tmp'):target=prep/source.name
 else:raise ValueError('External source requires an explicit retained source mapping')
 if target.exists():assert sha(target)==digest
 else:target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
 sources[str(target)]=digest
for source in [pathlib.Path('/tmp/prepare_e2b_native_state_control_v2.py'),pathlib.Path(__file__),pathlib.Path('/tmp/audit_e2b_native_state_control_v2.py')]:
 target=prep/source.name
 if target.exists():assert sha(target)==sha(source)
 else:shutil.copyfile(source,target)
 sources[str(target)]=sha(target)
for p in [proofpath,pathlib.Path(spec['closed_control_audit']),perf/'test_inference_e2b_native_state.py',perf/'inference_e2b_state_control.py',perf/'inference_e2b_native_state.py',perf/'inference_e2b_native_identity.py',perf/'inference_e2b_state_audit.py',prep/'e2b_native_state_probe_CPU_v2_UNADMITTED.json']:
 sources[str(p)]=sha(p)
for p,h in sources.items():assert sha(pathlib.Path(p))==h,p
label='adk-e2b-32k-native-state-control-native030-20261017-v2';auditlabel='adk-e2b-32k-native-state-audit-20261017-v2'
job=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=10,worker_threads=1,max_ram_gib=40,timeout_seconds=360,command=[str(root/'benchmarks/.venv/bin/python'),str(perf/'inference_e2b_state_control.py'),'run','--spec',str(specpath),'--output','{output}'],source_sha256=sources,decision=spec['contract'])
auditsources=dict(sources);retainer=prep/'retain_inference_evidence.py';auditsources[str(retainer)]=sha(retainer)
audit=dict(label=auditlabel,kind='cpu',gpus=[],cpu_threads=2,worker_threads=1,max_ram_gib=2,timeout_seconds=120,command=[str(root/'benchmarks/.venv/bin/python'),str(perf/'inference_e2b_state_audit.py'),'--output','{output}'],source_sha256=auditsources,decision='After terminal nativeE2B statecontrol only, independently verify exact9originalresponses/config/consumedprompts/sampling/loadedstate without qualitywaiver. Retainfailed/partialparent, noGPU successor.')
validate(job);validate(audit);state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
assert 'adk-qwen-32k-mirage-functional-shard12-native030-20261016-v2' in state['running']
for item,priority in [(job,'0-a28-zzn'),(audit,'0-a28-zzp-e2b-state-audit')]:
 assert item['label'] not in state['running']+state['pending'] and not (q/'jobs'/item['label']).exists()
 path=art/'preparation'/(item['label']+'.json');path.write_text(json.dumps(item,indent=2)+'\n');shutil.copyfile(path,prep/path.name)
 subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python','python',str(perf/'gpu_queue.py'),'enqueue',str(path)],cwd=root,text=True,capture_output=True,check=True)
 ready=next(p for p in (q/'ready').glob('*.json') if read(p)['label']==item['label']);ready.rename(ready.with_name(priority+'-'+item['label']+'.json'))
for p in (q/'ready').glob('*.json'):
 if read(p)['label']=='adk-qwen-32k-functional-audit-shard12-20261016-v1':p.rename(p.with_name('0-a27-qwen12-audit-before-e2b-state-'+read(p)['label']+'.json'))
print(json.dumps(dict(admitted=[label,auditlabel],running_at_admission=state['running'],GPU_source_files=len(sources),CPU_source_files=len(auditsources),maximum_model_responses=9,qualified=False)))
