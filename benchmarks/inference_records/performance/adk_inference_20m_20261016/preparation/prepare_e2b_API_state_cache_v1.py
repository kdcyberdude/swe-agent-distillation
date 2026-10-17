import hashlib,json,pathlib,shutil,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
baseline=perf/'research/inference_adk_e2b_api_functional_20261016_v2.json';spec=read(baseline);failure=d/'e2b_api_functional_closed_audit_v2.json';audit=read(failure)
assert audit['completed'] and audit['examples']==6 and audit['native_correct_candidate_incorrect']==[dict(dataset='gsm8k',index=85)] and audit['reported_native_engine_seed']==42
for name,digest in audit['source_sha256'].items():assert sha(pathlib.Path(name))==digest
request_path=next(pathlib.Path(name) for name in audit['source_sha256'] if name.endswith('/functional/requests.jsonl'));run=request_path.parent.parent
prepared=art/'e2b32k_API_state_control_v1';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
public=prepared/'original_six_requests.json'
requests=list(map(json.loads,request_path.read_text().splitlines()));assert len(requests)==6 and {r['index'] for r in requests}=={0,17,34,51,68,85}
encoded=json.dumps(requests,indent=2)+'\n'
if public.exists():assert public.read_text()==encoded
else:public.write_text(encoded)
seed=art/'e2b_closed_API_compile_cache_v1';seed.mkdir(exist_ok=True);manifest=seed/'manifest.json'
if not manifest.exists():
 code="""import hashlib,json,os,pathlib,shutil
source=pathlib.Path('/closed');target=pathlib.Path('/seed');rows=[]
for relative in ['cache/vllm','cache/triton','cache/cuda','tmp/torchinductor_root']:
 base=source/relative
 if not base.exists():continue
 for directory,children,files in os.walk(base):
  children[:]=sorted(n for n in children if not (pathlib.Path(directory)/n).is_symlink())
  for name in sorted(files):
   path=pathlib.Path(directory)/name
   if path.is_symlink() or not path.is_file():continue
   relative=path.relative_to(source);dst=target/relative;dst.parent.mkdir(parents=True,exist_ok=True)
   if dst.exists():assert hashlib.sha256(dst.read_bytes()).digest()==hashlib.sha256(path.read_bytes()).digest()
   else:shutil.copyfile(path,dst)
   dst.chmod(0o644);rows.append(dict(relative=str(relative),bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
result=dict(image_id=IMAGE,API_failure_sha256=FAILURE,files=rows,scope='Compilerfiles only from independently closed original compiledAPI engine42/.8/DP6 run; preserved relativepaths/privatecopies, no livecache or credentials/weights/IPC/workspaces. Changes no generationpolicy.')
(target/'manifest.json').write_text(json.dumps(result,indent=2)+'\\n');(target/'manifest.json').chmod(0o644)
print(json.dumps(dict(files=len(rows),bytes=sum(r['bytes'] for r in rows))))
""".replace('IMAGE',repr(spec['image_id'])).replace('FAILURE',repr(sha(failure)))
 subprocess.run(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','--mount',f'type=bind,source={run},target=/closed,readonly','--mount',f'type=bind,source={seed},target=/seed',spec['image_id'],'-c',code],check=True,timeout=120)
cache=read(manifest);assert cache['files'] and cache['API_failure_sha256']==sha(failure)
proof=dict(passed=True,admitted=False,model_startups=0,controller_CPU_cases=14,prepared=str(prepared),public_input=str(public),public_input_sha256=sha(public),cache_seed=str(seed),cache_manifest_sha256=sha(manifest),cache_files=len(cache['files']),cache_bytes=sum(r['bytes'] for r in cache['files']),API_failure_sha256=sha(failure),baseline_spec_sha256=sha(baseline),driver_sha256=sha(perf/'inference_adk_e2b_state_control.py'),test_sha256=sha(perf/'test_inference_adk_e2b_state_control.py'),scope='CPU/cache preparation only. Actualcontroller fullcontract/image/normalizer/Docker dryrun cannot close until native9response statecontrol passes. No API GPU admission or quality/speed/rootcause claim.')
(d/'e2b_API_state_control_CPU_preparation_v1_UNADMITTED.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(manifest,d/'e2b_closed_API_compile_cache_manifest_v1.json');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof,indent=2))
