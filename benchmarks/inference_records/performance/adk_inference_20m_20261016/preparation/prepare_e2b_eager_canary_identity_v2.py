import copy,hashlib,importlib.util,json,pathlib,shutil,socket,subprocess,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf))
import inference_adk_e2b_eager_canary_v2 as policy
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=read(perf/'research/inference_adk_e2b_eager_known_canary_20261016_v1.json');prepared=art/'e2b32k_eager_known_canary_v2';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
bundle=art/'e2b_native_identity_v2';bundle.mkdir(exist_ok=True);module=perf/'inference_e2b_native_identity.py';target=bundle/module.name
if target.exists():assert sha(target)==sha(module)
else:shutil.copyfile(module,target)
failure=d/'e2b_eager_known_canary_failure_audit_v1.json';assert read(failure)['completed']
spec.update(prepared=str(prepared),campaign_driver=str(perf/'inference_adk_e2b_eager_canary_v2.py'),campaign_driver_sha256=sha(perf/'inference_adk_e2b_eager_canary_v2.py'),identity_bundle=str(bundle),identity_source_sha256=sha(module),identity_failure_audit=str(failure),identity_failure_audit_sha256=sha(failure))
spec['overrides']['port']=20326;spec['overrides']['vllm_extra_args']+=['--worker-extension-cls','inference_e2b_native_identity.E2BNativeIdentity']
spec['contract']='Bounded retry of the zero-response E2B eager42 instrumentation failure. Same original BF16/KVauto/32K/engine42/.8/DP6/APCoff/maxseq6/chunk2048/eager/noFastprefill, same maximum12 natural512 greedy42/noLP canaries408/85/68/51/34/17 and original1501/reference/physicalGPU assignments. Official read-only worker-extension adds only a new collective RPC; no native method override or arithmetic change. Before inference require all six actual model-worker CUDAUUID/containerPID/globalDP EngineCore ancestor ranks, corroborated against raw NVML hostPIDs/NSpid and same-container cgroup for every CUDA owner. Retain raw evidence even on failed validation. Route each original case using observed globalDP-rank-to-UUID map rather than assuming NVML process titles or CVD ordinal order. Extra same-container EngineCore CUDA contexts are allowed, unrelated GPU owners are rejected. CPU tests cover missing/duplicate rank, UUID/PID/lineage/precision/seed/foreign-owner failures and actual physical routing. CPU full-reference/controller/frozen normalizer/Docker/image-primary-source/no-overrides checks before admission. Stop on first cohort loss; require both repeats exact and no losses; no automatic fullquality retry. Old failures remain binding. Short canary cannot qualify full1501/72histories/speed/final600s or Mirage. All0-5exclusive/GPU6excluded/22CPU195GiB/Docker16CPU64GiB/600sbound; preserve current running workers and caches.'
path=perf/'research/inference_adk_e2b_eager_known_canary_20261017_v2.json'
if path.exists():assert read(path)==spec
else:path.write_text(json.dumps(spec,indent=2)+'\n')
context=policy.original.original.contract(spec);assert len(context[1])==len(context[2])==1501
checks=[];leaf=[];raw=read(prepared/'run-config.json');sys.path.insert(0,str(prepared))
def fake(*a,**kw):
 assert len(kw['context'][1])==1501;leaf.append(True);return dict(CPU_model_leaf_intercepted=True)
def boundary(args,settings,configure):
 loader=importlib.util.spec_from_file_location('e2b_identity_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(raw|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,1,1,6,.8)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 assert f'type=bind,source={bundle},target=/native_identity,readonly' in command and 'PYTHONPATH=/native_identity' in command and 'ADK_NATIVE_IDENTITY_DIR=/kaggle/working/e2b_identity' in command
 assert command[command.index('--memory')+1]=='64g' and command[command.index('--cpus')+1]=='16'
 benchmark.campaign([],c,pathlib.Path('/CPU_NO_ENGINE'),None,clock=lambda:0.);checks.append(dict(actual_controller_normalizer_Docker_leaf=True))
policy.screen=fake;policy.original.original.native.run=boundary;policy.run(SimpleNamespace(spec=path,output=pathlib.Path(tempfile.mkdtemp(prefix='e2b-identity-CPU-',dir=art/'preparation'))),spec);assert len(checks)==len(leaf)==1
program='''import hashlib,importlib.util,json,pathlib,sys
sys.path.insert(0,'/identity');from inference_e2b_native_identity import E2BNativeIdentity
from vllm.v1.worker.gpu_worker import Worker
methods=[n for n in dir(E2BNativeIdentity) if not n.startswith('__')]
assert methods==['e2b_native_identity'] and not any(hasattr(Worker,n) for n in methods)
root=pathlib.Path(importlib.util.find_spec('vllm').origin).parent
names=['v1/worker/worker_base.py','v1/engine/core.py','v1/engine/core_client.py','v1/engine/async_llm.py','entrypoints/openai/completion/serving.py']
sources={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}
worker=(root/names[0]).read_text();core=(root/names[1]).read_text()
assert 'parallel_config.worker_extension_cls' in worker and 'assert not hasattr(worker_class, attr)' in worker and 'worker_class.__bases__ = worker_class.__bases__ +' in worker
assert 'process_title = f"EngineCore_DP{dp_rank}"' in core and 'set_process_title(process_title)' in core
print(json.dumps(dict(only_new_RPC_method=methods,native_methods_overridden=[],primary_source_sha256=sources,model_startups=0)))
'''
result=subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','3g','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--mount',f'type=bind,source={bundle},target=/identity,readonly','--entrypoint','/usr/bin/python3',spec['image_id'],'-'],input=program,text=True,capture_output=True,timeout=180)
(d/'e2b_native_identity_image_CPU_v2.log').write_text(result.stdout+result.stderr);assert result.returncode==0,(result.stdout,result.stderr)
image=json.loads(result.stdout.strip().splitlines()[-1]);(d/'e2b_native_identity_image_CPU_v2.json').write_text(json.dumps(image,indent=2)+'\n')
with socket.socket() as port:assert port.connect_ex(('127.0.0.1',20326))!=0
proof=dict(passed=True,model_startups=0,CPU_regressions=12,spec_sha256=sha(path),driver_sha256=spec['campaign_driver_sha256'],identity_source_sha256=sha(module),checks=checks,image=image,full_reference_examples=1501,scope='Actual full-reference/controller/frozen normalizer/Docker/leaf CPU replay and pinned-image native worker extension conflict/source checks. Twelve CPU identity regressions passed separately. GPU rank/UUID/header-route and canary outcomes remain unproved until the bounded GPU job; no fake GPU result or quality promotion.')
(d/'e2b_eager_known_canary_controller_CPU_v2.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
