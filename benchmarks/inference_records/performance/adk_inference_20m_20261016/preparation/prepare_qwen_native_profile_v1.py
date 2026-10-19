import hashlib,importlib.util,json,pathlib,shutil,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
sys.path.insert(0,str(perf));import inference_adk_qwen_profile_10m as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=json.loads((perf/'research/inference_adk_qwen_native_gdn_snapshot_20261016_v2.json').read_text());prepared=art/'qwen32k_native_profile_v1';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
spec['prepared']=str(prepared);flags=spec['overrides']['vllm_extra_args'];i=flags.index('--worker-cls');del flags[i:i+2]
flags+=['--profiler-config',json.dumps(dict(profiler='torch',torch_profiler_dir='/kaggle/working/decode_profile',torch_profiler_with_stack=False,ignore_frontend=True))]
spec['overrides']['port']=20305;spec.update(screen='profile',campaign_driver=str(perf/'inference_adk_qwen_profile_10m.py'),campaign_driver_sha256=sha(perf/'inference_adk_qwen_profile_10m.py'))
for key in ('snapshot_bundle','snapshot_sha256','phase_ports'):spec.pop(key)
spec['contract']='Short native Qwen32K decode CUDA profile after historical ADK time profile attributes96.23%of1200swindow tocompleteddecode. Existing native31Bprofile notduplicated. OriginalFP8checkpoint/xhigh/MTP4/FP32SSM/BF16KV/TP1PP6/defaultgraphs/APCon, originalexplicit6UUIDPCIorder physical0-5only/exclude6. One128-tokenwarmup, thenactual4Kand26Koriginalrealtoolhistory prompts with128greedy42fixedoutput aftercache reset, retainedcalls/responses. MetricsactualfourMTPpositions/positive draft/zero preemptionsrequired. AllsixworkerTorchCUDAtraces includeoriginaltarget/draftexecution; hardware/traceaudittolocate compute versus NCCLwaiting, nottransportwiretime. Validatedcompilerseedindependentcopies, startupnotinferencespeed. CPUfullcontroller/exactnormalizer/Dockerargv/cachebytecheck first. No Mirage/quality/final600scomparisongain claim. Fullfunctionalpolicyunchanged; largernewcontextsdeferred. Bound600squeue22CPU195GiB/Docker16CPU64GiB.'
path=perf/'research/inference_adk_qwen_native_profile_20261016_v1.json';path.write_text(json.dumps(spec,indent=2)+'\n')
sys.path.insert(0,str(prepared));base=json.loads((prepared/'run-config.json').read_text());checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('qwen_profile_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'])==(10,32768,24576,1,6)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 assert not any(':/native_probe' in v or ':/mirage' in v for v in command)
 flags=c['vllm_extra_args'];assert '--enable-prefix-caching' in flags and '--enforce-eager' not in flags and '--worker-cls' not in flags and '--profiler-config' in flags
 profile=json.loads(flags[flags.index('--profiler-config')+1]);assert profile['profiler']=='torch' and profile['torch_profiler_dir']=='/kaggle/working/decode_profile' and profile['ignore_frontend']
 checks.append(dict(actual_frozen_normalizer=True,actual_Docker_arguments=True,port=c['port'],visible_gpu_uuids=spec['serving_gpu_uuids'],profiler=profile))
controller.seed_cache=lambda seed,directory:None;controller.native.run=boundary;controller.verify_model=lambda spec:dict(CPU_test_stub=True)
controller.run(SimpleNamespace(spec=path,output=pathlib.Path(tempfile.mkdtemp(prefix='qwen-profile-cpu-'))/'controller'),spec);assert len(checks)==1
proof=dict(passed=True,model_startups=0,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),phases=checks,
 scope='Full controller, exact frozen normalization/Docker argv, actual matching-image cache manifest/everyfile bytes. Model verification/GPUstart/cachecopy explicitly stubbed; separate cache-copy tests already passed. No GPU/trace/timing/quality claim.')
(d/'qwen_native_profile_controller_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
