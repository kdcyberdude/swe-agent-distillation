import argparse,ast,hashlib,importlib.util,json,pathlib,shutil,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');queue=root/'benchmarks/results/training_perf/gpu_queue';sys.path.insert(0,str(perf));import inference_adk_31b_qualified_native_10m as controller
parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true');args=parser.parse_args();read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=perf/'research/inference_adk_31b_b1_functional_20261016_v1.json';base=read(source);parent=queue/'jobs/adk-31b-32k-b1-api-functional-native030-20261016-v1';assert read(parent/'job.json')['source_sha256'][str(source)]==sha(source)
settings=json.loads(json.dumps(base));prepared=art/'31b32k_qualified_native10m_v1';prepared.mkdir(exist_ok=True)
for name,digest in base['prepared_sources_sha256'].items():
 old=pathlib.Path(base['prepared'])/name;assert sha(old)==digest;new=prepared/name;new.parent.mkdir(parents=True,exist_ok=True)
 if new.exists():assert sha(new)==digest
 else:shutil.copyfile(old,new)
settings.update(prepared=str(prepared),campaign_driver=str(perf/'inference_adk_31b_qualified_native_10m.py'),campaign_driver_sha256=sha(perf/'inference_adk_31b_qualified_native_10m.py'),native_full_spec=str(source));settings['overrides']['port']=20325
controller.original.contract(settings);assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',settings['image']],text=True).strip()==settings['image_id']
sys.path.insert(0,str(prepared));module=importlib.util.spec_from_file_location('qualified_native10m_CPU_benchmark',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);campaign=benchmark.campaign;benchmark.IMAGE=settings['image'];controller.configure(benchmark,settings['serving_gpu_uuids']);assert benchmark.campaign is campaign
c=benchmark.normalize(read(prepared/'run-config.json')|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE');f=c['vllm_extra_args']
assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['max_tool_calls'],c['max_turns'],c['agent_profile'],c['competition_settings'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,200,800,'mini-swe',False,1,6,1,.8)
assert f[f.index('--seed')+1]=='42' and f[f.index('--max-num-seqs')+1]=='6' and '--no-enable-prefix-caching' in f and '--worker-cls' not in f and '--enforce-eager' not in f and '--kv-sharing-fast-prefill' not in f
assert 'CUDA_VISIBLE_DEVICES='+','.join(base['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3' and settings['image'] in command and command[command.index('--cpus')+1]=='16' and command[command.index('--memory')+1]=='64g'
cpu=d/'31b_qualified_native10m_template_CPU_v3.json';record=dict(passed=True,model_startups=0,GPU_admitted=False,CPU_regression_cases=10,driver_sha256=settings['campaign_driver_sha256'],test_sha256=sha(perf/'test_inference_adk_31b_qualified_native_10m.py'),original_full_spec_sha256=sha(source),prepared_sources_sha256=base['prepared_sources_sha256'],actual_frozen_normalizer_and_Docker=True,original_actor_campaign_preserved=True,real600s_hardware_observer_preserved=True,actual_image_ID_verified=True,actual_canonical_UUID_mask=True,scope='CPU static preparation only. Real original1501reference/source/model guards, exact frozen actor configuration andDocker mask/interpreter/16CPU64GiB checked. No fakefull-quality record or model startup. Actual quality prerequisite and every evidence SHA must pass before final spec/admission. Ten CPU cases cover full/partial/config/source gates, real campaign/observer, immutable cacheimage/config/quality/hash bindings and independent per-run verified-only copy. Seed layout mirrors originalrun compiler groups including tmp/torchinductor_root, preserving original in-container paths; all othertmp/IPC/HFcache omitted. Cache export/reuse only after successful terminal quality audit.')
if cpu.exists():assert read(cpu)==record
else:cpu.write_text(json.dumps(record,indent=2)+'\n')
helper=d/pathlib.Path(__file__).name
if helper.exists():assert sha(helper)==sha(pathlib.Path(__file__))
else:shutil.copyfile(pathlib.Path(__file__),helper)
audit_job=queue/'jobs/adk-31b-32k-b1-functional-audit-20261016-v1';receipt=audit_job/'receipt.json';audit=d/'31b_b1_functional_closed_audit_v1.json'
if not args.admit:
 print(json.dumps(dict(CPU_prepared=True,GPU_admitted=False,quality_prerequisite_pending=not receipt.exists(),actual_full_spec_unmodified=True,after_readiness_seconds=600)));raise SystemExit
assert receipt.exists() and read(receipt)['exit_code']==0 and not read(receipt)['timed_out'],'Independent terminal quality audit must close successfully first'
settings.update(native_full_quality=str(audit),native_full_quality_sha256=sha(audit));controller.contract(settings)
source_run=pathlib.Path(read(parent/'worker/campaign_location.json')['directory']);seed=art/'31b_native_compile_cache_seed_v1';manifest=seed/'manifest.json'
if not seed.exists():
 seed.mkdir()
 program='''import hashlib,json,os,pathlib,shutil
source=pathlib.Path('/source');target=pathlib.Path('/out');rows=[]
for group in ('cache/vllm','cache/triton','cache/cuda','tmp/torchinductor_root'):
 base=source/group
 if not base.exists():continue
 for directory,children,files in os.walk(base):
  children[:]=sorted(n for n in children if not (pathlib.Path(directory)/n).is_symlink())
  for name in sorted(files):
   p=pathlib.Path(directory)/name
   if p.is_symlink() or not p.is_file():continue
   relative=p.relative_to(source);out=target/relative;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out);out.chmod(0o644)
   with out.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
   rows.append(dict(relative=str(relative),bytes=out.stat().st_size,sha256=digest))
assert rows
value=dict(files=rows,source_run=SOURCE_RUN,image_id=IMAGE_ID,native_full_spec_sha256=SPEC_SHA,native_full_quality_sha256=QUALITY_SHA,scope='Only compiler groups cache/vllm,triton,cuda andtmp/torchinductor_root fromactualclosed independentlyqualified nativeB1 run; immutable source mountedreadonly, symlinks omitted. Relative placement preserves original in-container compiler-module paths. No othertmp/IPC/HFcache/credentials/checkpointweights or live cache snapshot. Framework cache keys still control hits; no CUDAgraphinstance serialized. Verified files copied independently into newrun compiler paths before modelstart.')
pathlib.Path('/out/manifest.json').write_text(json.dumps(value,indent=2)+'\\n')
print(json.dumps(dict(cache_files=len(rows),cache_bytes=sum(r['bytes'] for r in rows))))
'''.replace('SOURCE_RUN',repr(str(source_run))).replace('IMAGE_ID',repr(settings['image_id'])).replace('SPEC_SHA',repr(sha(source))).replace('QUALITY_SHA',repr(sha(audit)))
 output=subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','2g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={source_run},target=/source,readonly','--mount',f'type=bind,source={seed},target=/out',settings['image_id'],'-'],input=program,text=True,capture_output=True);(d/'31b_native_compile_cache_export_v1.log').write_text(output.stdout+output.stderr);assert output.returncode==0
cache=read(manifest);assert cache['source_run']==str(source_run) and cache['native_full_quality_sha256']==sha(audit);settings['compile_cache']=dict(directory=str(seed),manifest_sha256=sha(manifest));controller.contract(settings)
cacheproof=d/'31b_native_compile_cache_seed_CPU_v1.json';cacheproof.write_text(json.dumps(dict(passed=True,model_startups=0,manifest=str(manifest),manifest_sha256=sha(manifest),compiler_files=len(cache['files']),compiler_bytes=sum(r['bytes'] for r in cache['files']),source_run=str(source_run),quality_audit_sha256=sha(audit),scope=cache['scope']),indent=2)+'\n');shutil.copyfile(manifest,d/'31b_native_compile_cache_manifest_v1.json')
settings['contract']='Fresh600s realADK native baseline for fully independentlyqualified original31B B1 policy: TP1PP6/DP1/canonical0-5/BF16/originalW4A16QAT/engine42/.8/APCoff/maxseq6/chunk2048/compileddefaults/languageonly/noFastprefill/32768/24576/mini-swe/200tools/800turns/noCompetition. Original13actor/runtime/task/source files unchanged, only port differs. Wrapper preserves actualserialactor campaign and real600s hardware observer and fixesexplicitUUIDmask to match fullquality; numericDockerordinal mask would change physicalpipelineorder. Actualfull1501/noLoss/raw0preemptions/B1/UUID/seed audit andevery evidenceSHA mustpass first. ExistinghistoricalTP2PP3/engine0 performance is different/unqualifiedmode and isnotreused as this baseline. Bootcounteradmission onall0-5 beforestartup, sixGPU DRAM/PCIe/NVML energy and FLOPledger over600s; build/startup/cleanupexcluded fromwindow, tools/setup/grading/retentionincluded. No Mirage/fullpersistentmegakernel orallthree-model promotion. Reusequalifiednative results as future candidate controls only in same mode; matchedworkloadshortcomparisons remain separate fromdifferent ADKtrajectories. Bound1800s/22CPU195GiB/Docker16CPU64GiB/exclude6.'
path=perf/'research/inference_adk_31b_qualified_native10m_20261017_v1.json'
if path.exists():assert read(path)==settings,'Preserve a differing retained final spec'
else:path.write_text(json.dumps(settings,indent=2)+'\n')
job=read(parent/'job.json');job.update(label='adk-31b-32k-qualified-native10m-native030-20261017-v1',timeout_seconds=1800,command=[str(root/'benchmarks/.venv/bin/python'),str(perf/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],decision=settings['contract']);pins=dict(job['source_sha256']);pending=[pathlib.Path(settings['campaign_driver']),perf/'inference_adk_admitted_campaign.py'];seen=set()
while pending:
 p=pending.pop()
 if p in seen:continue
 seen.add(p)
 for node in ast.walk(ast.parse(p.read_text())):
  names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
  for name in names:
   module=perf/(name.split('.')[0]+'.py')
   if module.exists():pending.append(module)
localmanifest=d/'31b_native_compile_cache_manifest_v1.json';assert sha(localmanifest)==sha(manifest)
for p in [*seen,path,audit,receipt,cpu,helper,localmanifest,cacheproof,perf/'test_inference_adk_31b_qualified_native_10m.py']:pins[str(p)]=sha(p)
job['source_sha256']=pins
state=json.loads(subprocess.check_output([str(root/'benchmarks/.venv/bin/python'),str(perf/'gpu_queue.py'),'status'],text=True));assert not state['sensing_error'] and state['excluded_indices']==[6]
for label in state['running']+state['pending']:
 if label.startswith('adk-'):
  for p,h in read(queue/'jobs'/label/'job.json')['source_sha256'].items():assert sha(pathlib.Path(p))==h,p
from gpu_queue import validate
validate(job);target=art/'preparation/31b_qualified_native10m_v1_job.json';target.write_text(json.dumps(job,indent=2)+'\n');subprocess.run([str(root/'benchmarks/.venv/bin/python'),str(perf/'gpu_queue.py'),'enqueue',str(target)],check=True);ready=next(p for p in (queue/'ready').glob('*.json') if read(p)['label']==job['label']);ready.rename(ready.with_name('0-a28-zzf-31b-qualified-native10m-'+job['label']+'.json'));shutil.copyfile(target,d/target.name)
print(json.dumps(dict(admitted=job['label'],post_ready_seconds=600,source_pins=len(pins),after_current_jobs=state['running'],quality_complete_1501_verified=True)))
