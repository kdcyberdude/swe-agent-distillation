import copy,hashlib,importlib.util,json,pathlib,shutil,socket,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf))
import inference_adk_31b_pp6_softcap_screen as policy
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=read(perf/'research/inference_adk_31b_qualified_native10m_20261017_v1.json');audit=d/'31b_qualified_native10m_closed_audit_v1.json';assert read(audit)['valid_real_600second_actor_window']
prepared=art/'31b32k_pp6_softcap_screen_v1';prepared.mkdir(exist_ok=True)
for name,digest in base['prepared_sources_sha256'].items():
 source=pathlib.Path(base['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
runtime=read(d/'31b_pp6_softcap_runtime_v1_UNADMITTED.json');bundle=pathlib.Path(runtime['bundle'])
for name,digest in runtime['files_sha256'].items():assert sha(bundle/name)==digest
spec=copy.deepcopy(base);spec.update(prepared=str(prepared),campaign_driver=str(perf/'inference_adk_31b_pp6_softcap_screen.py'),campaign_driver_sha256=sha(perf/'inference_adk_31b_pp6_softcap_screen.py'));spec['overrides']['port']=20327;spec['overrides']['vllm_extra_args']+=['--worker-cls',policy.WORKER]
spec['mirage']={k:runtime[k] for k in ['bundle','files_sha256','operation_qualification','operation_qualification_sha256']};spec['mirage'].update(baseline_readout=str(d.parent/'ten_minute/readout10_31b_qualified_native_v1.json'),baseline_readout_sha256=sha(d.parent/'ten_minute/readout10_31b_qualified_native_v1.json'))
spec['contract']='Short57response same-engine native/Mirage/native selectedexactBF16 softcap screen, not a600s test. Native full1501/B1 and actual600s baseline independentlyclosed first. SameoriginalW4A16QAT/BF16/KVauto/32K/canonical0-5/TP1PP6/DP1/engine42/.8/APCoff/compileddefaults/maxseq6/chunk2048/noFastprefill. Exact originalsixreal growinghistories ×3turns ×fixed128/top5/5e-4/greedy42/uncachedwork and3warmups; rawpreempt0; nativezero/candidateonlyGPU5positive effectivecounter gates. Outer actualsoftcap input/nativeBF16/F64 audit afterscreen. OriginalqualifiedSO/library/source/archsemantics unchanged. Reusevalidatedclosed2173-file native compilerseed intoindependentprivatecache; frameworkmustdecidecorrect cachekeysforchangedworker, no livecache mutation. Fullcandidatequality against1458correctB1union andfinal600s onlyifclearwholemodel gain; noautomatic expensivefollowup. NineCPU tests plus actualfullcontroller/reference/normalizer/Docker/cacheloop checks beforeadmission. All0-5exclusive/exclude6/22CPU195GiB/Docker16CPU64GiB/1200sbound; currentQwen shard anditsCPUaudit preservepriority. Thisselectedkernel isnot a fullpersistent megakernel.'
path=perf/'research/inference_adk_31b_pp6_softcap_screen_20261017_v1.json'
if path.exists():assert read(path)==spec
else:path.write_text(json.dumps(spec,indent=2)+'\n')
assert len(policy.contract(spec)['sessions'])==6
copied=[];checked=[];raw=read(prepared/'run-config.json');sys.path.insert(0,str(prepared));workspace=pathlib.Path(tempfile.mkdtemp(prefix='31b-softcap-screen-CPU-',dir=art/'preparation'))
def boundary(args,settings,configure):
 loader=importlib.util.spec_from_file_location('31b_softcap_screen_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(raw|settings['overrides'],prepared);original_copy=policy.qualified_native.shutil.copyfile
 try:
  policy.qualified_native.shutil.copyfile=lambda src,dst:copied.append((src,dst))
  command=benchmark.docker_command(c,prepared,workspace,'CPU_NO_ENGINE')
 finally:policy.qualified_native.shutil.copyfile=original_copy
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,1,6,1,.8)
 assert c['native_vllm_python']=='/usr/bin/python3' and 'CUDA_VISIBLE_DEVICES='+','.join(settings['serving_gpu_uuids']) in command and 'PYTHONPATH=/mirage' in command and 'ADK_MIRAGE_SPEC=/mirage/spec.json' in command and str(bundle)+':/mirage:ro' in command
 assert command[command.index('--cpus')+1]=='16' and command[command.index('--memory')+1]=='64g' and len(copied)==2173
 seed=pathlib.Path(spec['compile_cache']['directory']);assert all(pathlib.Path(a).is_relative_to(seed) and pathlib.Path(b).is_relative_to(workspace) for a,b in copied)
 checked.append(dict(actual_controller_frozen_normalizer_Docker=True,validated_private_cache_copy_calls=len(copied),model_leaf_not_executed=True))
policy.native.run=boundary;policy.run(SimpleNamespace(spec=path,output=workspace/'out'),spec);assert len(checked)==1
with socket.socket() as port:assert port.connect_ex(('127.0.0.1',20327))!=0
proof=dict(passed=True,model_startups=0,CPU_regression_cases=9,spec_sha256=sha(path),driver_sha256=spec['campaign_driver_sha256'],source_sha256={str(p):sha(p) for p in [perf/'inference_adk_31b_pp6_softcap_screen.py',perf/'test_inference_adk_31b_pp6_softcap_screen.py',perf/'inference_adk_31b_qualified_native_10m.py']},checks=checked,native_full_quality_audit_sha256=spec['native_full_quality_sha256'],native_600s_audit_sha256=sha(audit),scope='Actualfullcandidatecontract/frozen normalizer/Docker/2173validatedprivatecache-copy destinations. Onlyactualcachecopy and modelcampaign leaves intercepted in CPU replay; cachevalidation reads all originalbytes first. NineCPU regressions pass after smallcache-reuse integration. GPU compiledselector/counter/output/F64/speed remain unqualified until bounded57response screen; nofullcandidate/final600s promotion.')
(d/'31b_pp6_softcap_screen_controller_CPU_v2.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
