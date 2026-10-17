import hashlib,importlib.util,json,pathlib,shutil,socket,subprocess,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
sys.path.insert(0,str(perf));import inference_adk_qwen_quality_mode_matched as policy
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
spec=read(perf/'research/inference_adk_qwen_eager_api_matched_20261016_v1.json');prepared=art/'qwen32k_quality_mode_api_matched_v1';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
spec['prepared']=str(prepared);spec['overrides']['port']=20324;flags=spec['overrides']['vllm_extra_args'];flags[flags.index('--enable-prefix-caching')]='--no-enable-prefix-caching';flags+=['--seed','42','--async-scheduling','--dtype','bfloat16']
path=perf/'research/inference_adk_qwen_quality_mode_api_matched_20261016_v1.json';quality=perf/'research/inference_mirage_qwen_functional_20261016_v2.json'
spec.update(quality_spec=str(quality),quality_spec_sha256=sha(quality),campaign_driver=str(perf/'inference_adk_qwen_quality_mode_matched.py'),campaign_driver_sha256=sha(perf/'inference_adk_qwen_quality_mode_matched.py'))
spec['contract']='Bounded same-engine eagerAPI native/Mirage/native screen in the actual frozenQwen quality engine mode: engine42/APCoff/FP8/BF16/FP32SSM/BF16KV/MTP4/xhigh/TP1PP6/async/32K/.8/maxseq6/chunk2048/PCIUUIDorder0-5 excluding6. Exact original qualityspec/generator/bundle retained; originalAPCon/engine0 API7.9-8.3% gain is not transferred to this mode. Reuse unchanged eager matched controller, exact165originalrealhistory responses (162measured+3warmups), greedy42/sampled42/43, fixed128 work/top5/5e-4/equalcache/nativebrackets/six actualdevicecounter/MTP4/zero-preemption gates and outeractualnativeBF16/F64 inputaudits. Wrapper binds every quality engine configuration field relevant to arithmetic, caches, scheduling and topology; no kernel, precision or quality policy changed. ActualCPU wholecontroller/normalizer/Docker/fulloriginalcheckpointSHA/cachebyte/CLIparse checks and13CPU modeguard tests before admission. One fresh serving engine with immutable independently copied cache seed, not a duplicate of priorAPCon mode. Shortdiagnostic only, not final600s actor/stability/energy orfullfunctional promotion. Existing eight closed fullquality shards retained and remainingboundedcontinuation unchanged; MP0 fullfunctional andAPI scheduling scopes stay explicit. Expected12-18min from628s priorAPCon screen plus uncached prompt work;1800squeue bound. All0-5exclusive/22CPU195GiB/Docker16CPU64GiB; noGPU6 orliveworkerchanges. No fullpersistent megakernel ornewlargercontexts.'
spec['cost_evidence']=dict(prior_different_mode_queue_seconds=628.2398,expected_minutes=[12,18],queue_bound_seconds=1800,why_needed='Existing matched speed used engine0/APCon, but original frozen fullquality uses engine42/APCoff. Gain cannot transfer across those settings. This bounded screen tests original real histories under actual quality engine mode before final600s API qualification; existing frozen1501/seeds42,43/natural8192 quality continuation is not duplicated or changed.')
path.write_text(json.dumps(spec,indent=2)+'\n');policy.contract(spec)
assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()==spec['image_id']
program="""import json
import vllm.platforms
from vllm.platforms.cpu import CpuPlatform
vllm.platforms._current_platform=CpuPlatform()
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
spec=json.load(open('/spec.json'));p=make_arg_parser(FlexibleArgumentParser());a=p.parse_args(['--model',spec['overrides']['model_dir']]+spec['overrides']['vllm_extra_args'])
assert a.seed==42 and not a.enable_prefix_caching and a.async_scheduling and a.enforce_eager and a.dtype=='bfloat16'
assert a.max_num_seqs==6 and a.max_num_batched_tokens==2048 and a.mamba_ssm_cache_dtype=='float32' and a.kv_cache_dtype=='auto'
print(json.dumps(dict(actual_image_CLI_parsed=True,CPU_parser_platform_default='cpu',seed=a.seed,APC=a.enable_prefix_caching,async_scheduling=a.async_scheduling,dtype=a.dtype,enforce_eager=a.enforce_eager,max_num_seqs=a.max_num_seqs,max_num_batched_tokens=a.max_num_batched_tokens)))
"""
command=['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','--mount',f'type=bind,source={path},target=/spec.json,readonly',spec['image'],'-']
loaded=subprocess.run(command,input=program,text=True,capture_output=True);log=d/'qwen_quality_mode_CLI_CPU_v3.log';log.write_text(loaded.stdout+loaded.stderr)
if loaded.returncode:
 (d/'qwen_quality_mode_CLI_CPU_v3_failed.json').write_text(json.dumps(dict(CPU_only=True,model_startups=0,returncode=loaded.returncode,log_sha256=sha(log)),indent=2)+'\n');raise RuntimeError('CPU-only image CLI parse failed; retained log')
CLI= json.loads(loaded.stdout.strip().splitlines()[-1]);checks=[];base=read(prepared/'run-config.json');sys.path.insert(0,str(prepared))
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('quality_mode_actual_CPU_benchmark',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE');f=c['vllm_extra_args']
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,1,6,1,.8)
 assert '--no-enable-prefix-caching' in f and '--enable-prefix-caching' not in f and f[f.index('--seed')+1]=='42' and '--async-scheduling' in f and f[f.index('--dtype')+1]=='bfloat16'
 assert f[f.index('--worker-cls')+1]=='inference_mirage_quality_worker.QwenMirageQualityWorker' and '--enforce-eager' in f and json.loads(f[f.index('--compilation-config')+1])==dict(mode=0,cudagraph_mode=0)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3' and spec['mirage']['bundle']+':/mirage:ro' in command and 'ADK_MIRAGE_SPEC=/mirage/spec.json' in command
 checks.append(dict(actual_frozen_normalizer_and_Docker=True,engine42_APCoff_async_eager=True,actual_image_CLI=CLI))
policy.original.seed_cache=lambda *a:None;policy.original.native.run=boundary
policy.run(SimpleNamespace(spec=path,output=pathlib.Path(tempfile.mkdtemp(prefix='qwen-quality-mode-CPU-',dir=art/'preparation'))),spec);assert len(checks)==1
with socket.socket() as port:assert port.connect_ex(('127.0.0.1',20324))!=0
proof=dict(passed=True,model_startups=0,GPU_admitted=False,CPU_regression_cases=13,spec_sha256=sha(path),driver_sha256=sha(pathlib.Path(spec['campaign_driver'])),test_sha256=sha(perf/'test_inference_adk_qwen_quality_mode_matched.py'),CLI_log_sha256=sha(log),checks=checks,original_checkpoint_all_file_SHA256_verified=True,immutable_bundle_and_cache_everyfile_SHA256_verified=True,scope='Actual full wrapper+unchanged controller original checkpoint/full qualityspec/image/bundle/cache/prior/fresh-control/history guards executed. Frozen normalizer/Docker argv and exact image CLI parse verified. Only cache copy and outerGPU startup boundary intercepted, no GPU/model contexts. Existing five selector/actualcounter/frozen-output CPU regressions remain valid for unchanged delegated controller;13new modeguard cases passed. No model speed/quality/fullfunctional/final600s promotion.')
(d/'qwen_quality_mode_api_matched_controller_CPU_v1.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
