import hashlib,json,pathlib,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-native-boundary-snapshot-20261016-v1';assert json.loads((job/'receipt.json').read_text())['exit_code']==0
source=pathlib.Path(json.loads((job/'worker/native_after/campaign_location.json').read_text())['directory']);config=json.loads((source/'server_config.json').read_text());assert config['serving_image_id']=='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
dest=art/'qwen_native_compile_cache_seed_v1';dest.mkdir(exist_ok=False)
program='''import hashlib,json,os,pathlib,shutil
source=pathlib.Path('/source/cache');target=pathlib.Path('/out/cache');rows=[]
for group in ('vllm','triton','cuda'):
 base=source/group
 if not base.exists():continue
 for directory,children,files in os.walk(base):
  children[:]=sorted(n for n in children if not (pathlib.Path(directory)/n).is_symlink())
  for name in sorted(files):
   p=pathlib.Path(directory)/name
   if p.is_symlink() or not p.is_file():continue
   relative=p.relative_to(source);out=target/relative;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out);out.chmod(0o644)
   with out.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
   rows.append(dict(relative=str(relative),bytes=out.stat().st_size,sha256=digest))
pathlib.Path('/out/manifest.json').write_text(json.dumps(dict(files=rows,source_run=SOURCE_RUN,image_id=IMAGE_ID,scope='Closed native-engine compiler caches only; every file copied independently and hashed. No HF cache, credentials, model weights or live cache copied. Actual compiler cache keys still govern reuse; no CUDA graph instance is serialized.'),indent=2)+'\\n')
print(json.dumps(dict(files=len(rows),bytes=sum(r['bytes'] for r in rows))))
'''.replace('SOURCE_RUN',repr(str(source))).replace('IMAGE_ID',repr(config['serving_image_id']))
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={source},target=/source,readonly','--mount',f'type=bind,source={dest},target=/out',config['serving_image_id'],'-'],input=program,text=True,check=True)
manifest=dest/'manifest.json';checked=json.loads(manifest.read_text());assert checked['files']
proof=dict(passed=True,manifest=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),files=len(checked['files']),bytes=sum(r['bytes'] for r in checked['files']),source_run=str(source),image_id=config['serving_image_id'],scope=checked['scope'])
output=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/qwen_native_compile_cache_seed_cpu_v1.json';output.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
