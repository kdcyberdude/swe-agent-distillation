import hashlib,importlib.util,json,pathlib,shutil,subprocess,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
sys.path.insert(0,str(perf));import inference_adk_qwen_eager_matched as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=json.loads((perf/'research/inference_adk_qwen_production_matched_20261016_v1.json').read_text());prepared=art/'qwen32k_eager_api_matched_v1';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
quality=json.loads((perf/'research/inference_mirage_qwen_functional_20261016_v2.json').read_text());spec['mirage'].update(bundle=quality['bundle'],files_sha256=quality['bundle_sha256'])
for name,digest in spec['mirage']['files_sha256'].items():assert sha(pathlib.Path(spec['mirage']['bundle'])/name)==digest
spec['prepared']=str(prepared);flags=spec['overrides']['vllm_extra_args'];flags[flags.index('--worker-cls')+1]='inference_mirage_quality_worker.QwenMirageQualityWorker'
flags+=['--enforce-eager','--compilation-config',json.dumps(dict(mode=0,cudagraph_mode=0))];spec['overrides']['port']=20313
spec.update(campaign_driver=str(perf/'inference_adk_qwen_eager_matched.py'),campaign_driver_sha256=sha(perf/'inference_adk_qwen_eager_matched.py'))
spec.pop('phase_ports');spec['fresh_native_eager']=str(d/'qwen_native_eager_config_closed_audit_v1.json');spec['fresh_native_eager_sha256']=sha(pathlib.Path(spec['fresh_native_eager']))
seed=json.loads((perf/'research/inference_adk_qwen_native_eager_config_20261016_v1.json').read_text());spec['cache_seed']=seed['cache_seed'];spec['cache_manifest_sha256']=seed['cache_manifest_sha256'];spec['serving_gpu_uuids']=seed['serving_gpu_uuids']
spec['contract']='Bounded stable-eager API native/Mirage/native replay, oneengine toamortizestartup andbracketthesame actualruntime. Latesttwofresh nativeeagerAPIengines havebit-identical headinputs/logits/firsttoken/all920parameters andidenticalselectedGDNconfigs; defaultcompiledfreshengines remainunqualified. Existing162responseeagercontrol wasOFFLINE MP0, so doNOTreuseitasAPIevidence. APIworker usesexactpreviousqualified originalQualityWorker bundle, actualRPCselectors musteffectiveonall6 andnativecounterszero/candidatepositiveall6; no newkernel/math/precision. Sixoriginalreal4K-26Kxhighhistories x3growingturns xgreedy42/sampled42/43 xthreephases=162measuredresponses,3warmupsoutsidephase timing. OriginalFP8/FP32SSM/BF16KV/MTP4/xhigh/APCon/TP1PP6/32K/maxseq6/chunk2048/.8memory/exactPCIUUIDorderphysical0-5/exclude6 unchanged. Exacttokens/top5/maxcommonlp5e-4/equalcachedwork/zeropreemptions andpositive4positionMTP preserved; actual96nativeBF16/F64checks afterphasewindow; positive gainallthreepoliciesneededbeforefurtherexpensiveeagerqualification. Rawmetrics+requests/responses/counterRPCretained. Explicitenforceeager/compilationmode0/cudagraph0; thisisNOTproductioncompiledgain. Beforefullcorpus, finishCPUwholecontroller/realnormalizer/Dockerargv/cachebytes/actualeagerselectorconfig and five effectivedispatch/frozenoutputnegativeCPUtests. Reuseunchangedqualifiedbundle andindependent validatedcompilerseedcopy; sourcepins/caches/failedcompiledresults intact. Expected~8-10minincludingstartup;1500squeuebound22CPU195GiB/Docker16CPU64GiB. Notfinal600sADKactor orfullfunctionalquality; nofullpersistentmegakernel andnolargercontexts.'
path=perf/'research/inference_adk_qwen_eager_api_matched_20261016_v1.json';path.write_text(json.dumps(spec,indent=2)+'\n')
program='''import json
from types import SimpleNamespace as NS
from vllm.config import CompilationConfig
from inference_mirage_quality_worker import require_eager,QwenMirageQualityWorker
c=CompilationConfig(mode=0,cudagraph_mode=0);require_eager(NS(model_config=NS(enforce_eager=True),vllm_config=NS(compilation_config=c)))
print(json.dumps(dict(actual_quality_worker_import=True,compilation_mode=c.mode.value,cudagraph_mode=c.cudagraph_mode.value,worker_class=QwenMirageQualityWorker.__name__)))
'''
loaded=subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','-e','PYTHONPATH=/mirage','--mount',f'type=bind,source={spec["mirage"]["bundle"]},target=/mirage,readonly',spec['image'],'-'],input=program,text=True,capture_output=True,check=True);worker_check=json.loads(loaded.stdout.strip().splitlines()[-1])
sys.path.insert(0,str(prepared));base=json.loads((prepared/'run-config.json').read_text());checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('qwen_eager_api_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,1,6,.8)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 assert spec['mirage']['bundle']+':/mirage:ro' in command and 'PYTHONPATH=/mirage' in command and 'ADK_MIRAGE_SPEC=/mirage/spec.json' in command
 flags=c['vllm_extra_args'];assert '--enforce-eager' in flags and '--enable-prefix-caching' in flags and flags[flags.index('--worker-cls')+1]=='inference_mirage_quality_worker.QwenMirageQualityWorker'
 assert json.loads(flags[flags.index('--compilation-config')+1])==dict(mode=0,cudagraph_mode=0)
 checks.append(dict(actual_frozen_normalizer=True,actual_Docker_arguments=True,port=c['port'],visible_gpu_uuids=spec['serving_gpu_uuids'],quality_worker=worker_check))
controller.seed_cache=lambda seed,directory:None;controller.native.run=boundary;controller.verify_model=lambda spec:dict(CPU_test_stub=True)
controller.run(SimpleNamespace(spec=path,output=pathlib.Path(tempfile.mkdtemp(prefix='qwen-eager-api-cpu-'))/'controller'),spec);assert len(checks)==1
proof=dict(passed=True,model_startups=0,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),phases=checks,
 scope='Full controller, actual prior/fresh-eager prerequisites and bundle/cacheeveryfile/image validation; exact frozen normalization/Docker argv; actual existing qualityworker import/real CompilationConfig require_eager in exactimage. Cachecopy/modelverify/GPUstartup explicitlystubbed; no hardware/quality/speedclaim. Separate five RPCdispatch/frozenoutput CPUtests required.')
(d/'qwen_eager_api_matched_controller_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
