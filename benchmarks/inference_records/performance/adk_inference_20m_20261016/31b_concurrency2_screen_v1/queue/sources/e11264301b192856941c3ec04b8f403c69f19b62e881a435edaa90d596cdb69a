import hashlib,importlib.util,io,json,pathlib,shutil,socket,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf))
import inference_adk_31b_concurrency_screen as policy
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=read(perf/'research/inference_adk_31b_qualified_native10m_20261017_v1.json');prepared=art/'31b32k_concurrency2_screen_v1';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
canary=d/'31b_concurrency2_canary_closed_audit_v2.json';spec.update(prepared=str(prepared),campaign_driver=str(perf/'inference_adk_31b_concurrency_screen.py'),campaign_driver_sha256=sha(perf/'inference_adk_31b_concurrency_screen.py'),concurrency_canary=str(canary),concurrency_canary_sha256=sha(canary));spec['overrides']['port']=20332
spec['contract']='Bounded native31B serial/concurrency2/serial longhistory screen after independentlyclosed24response canary withno nativeB1correctloss andstable repeats. NativePP6 full1501/1458correct reference and actual600s baseline reused; B2hasnotpassedfullquality. SameoriginalQAT/BF16/KVauto/TP1PP6/DP1/canonical0-5/engine42/.8/APCoff/maxseq6/chunk2048/compileddefaults/noFastprefill/32K. Same6real growinghistories x3turns xfixed128greedy42/top5/5e-4/cache0/rawpreempt0;54measured+3identicalwarmups. Changeonlyhost in-flight requests1to2 inone freshengine, serialcontrols bracketcandidate. Requireexacttokens/text/finish/top5/logprob tolerance andidenticaluncachedwork beforequalifiedspeedratio; frozenmismatch retainedasfailedscreen. NativeactualNVML sixPPworker UUIDs verified. Allthreadresponses persisted beforevalidation, failonpreemption/cachedwork/incomplete fixedwork. Aggregateindependentrequestthroughput only, not singlelatency, Mirage orclosedloopactor gain. No automaticfullfunctional/GPU followup, full1501/no-loss against1458reference andfinal600s stillneededifpromising. ActualCPU6regressions plusrealinputleaf/frozen normalizer/Docker/validated2173closedcompilecache/privatecopychecks beforeadmission. All0-5exclusive/GPU6excluded/22CPU195GiB/Docker16CPU64GiB/600sbound. Preserve currentQwen10GPU/CPUauditfirst. No fullpersistentmegakernel orlargercontexts.'
path=perf/'research/inference_adk_31b_concurrency2_screen_20261017_v1.json'
if path.exists():assert read(path)==spec
else:path.write_text(json.dumps(spec,indent=2)+'\n')
cache=policy.contract(spec);assert len(cache['files'])==2173
workspace=pathlib.Path(tempfile.mkdtemp(prefix='31b-concurrency-screen-CPU-',dir=art/'preparation'));leaf=workspace/'leaf';leaf.mkdir();payloads=[]
class StopBeforeHTTP(Exception):pass
saved=(policy.post,policy.b1.actual_workers,policy.urlopen)
try:
 policy.b1.actual_workers=lambda uuids:[];policy.urlopen=lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="CPU_fixture"} 0\n')
 def stop(port,route,payload):payloads.append(payload);raise StopBeforeHTTP('CPU fixture, no model reply')
 policy.post=stop
 try:policy.screen([],dict(model=spec['overrides']['model'],port=20332),leaf,None,clock=lambda:0.,spec=spec)
 except StopBeforeHTTP:pass
 else:raise AssertionError('Must intercept before HTTP')
finally:policy.post,policy.b1.actual_workers,policy.urlopen=saved
data=read(pathlib.Path(spec['data']));assert len(payloads)==1 and payloads[0]['prompt']==data['sessions'][0]['turns'][0]['prompt_token_ids'] and payloads[0]['max_tokens']==payloads[0]['min_tokens']==128 and payloads[0]['logprobs']==5
raw=read(prepared/'run-config.json');sys.path.insert(0,str(prepared));copies=[];checks=[]
def boundary(args,settings,configure):
 loader=importlib.util.spec_from_file_location('31b_concurrency_screen_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);configure(benchmark);c=benchmark.normalize(raw|settings['overrides'],prepared);previous=policy.qualified.shutil.copyfile
 try:
  policy.qualified.shutil.copyfile=lambda a,b:copies.append((a,b));command=benchmark.docker_command(c,prepared,workspace/'private','CPU_NO_ENGINE')
 finally:policy.qualified.shutil.copyfile=previous
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,1,6,1,.8)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(settings['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3' and '--worker-cls' not in c['vllm_extra_args'] and '--enforce-eager' not in c['vllm_extra_args'] and len(copies)==2173
 assert all(pathlib.Path(a).is_relative_to(pathlib.Path(spec['compile_cache']['directory'])) and pathlib.Path(b).is_relative_to(workspace/'private') for a,b in copies)
 checks.append(dict(actual_controller_frozen_normalizer_Docker=True,private_compile_cache_copy_calls=len(copies)))
policy.native.run=boundary;policy.run(SimpleNamespace(spec=path,output=workspace/'out'),spec);assert len(checks)==1
with socket.socket() as port:assert port.connect_ex(('127.0.0.1',20332))!=0
proof=dict(passed=True,model_startups=0,HTTP_requests_sent=0,CPU_regression_cases=6,spec_sha256=sha(path),driver_sha256=spec['campaign_driver_sha256'],actual_spec_input_leaf_checked_beforeHTTP=True,checks=checks,canary_independent_audit_sha256=sha(canary),scope='SixCPU cases verifythreads/fixedwork/strictoutput/top5/cache/preempt/partialretention andrejectincompletecanary. Real18historyinputleaf reachesfirstwarmuppayload beforeHTTP; onlyGPUidentity/metrics/HTTPleaves intercepted, no modelreplies faked. Actualfullcontract/normalizer/Docker/2173privatecachedestinations valid. ShortGPU matchedscreen stillunqualified; no fullquality/speed/final600s claim.')
(d/'31b_concurrency2_screen_controller_CPU_v1.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
