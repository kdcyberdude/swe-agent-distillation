import copy,hashlib,importlib.util,io,json,pathlib,re,shutil,socket,sys,tempfile,threading
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');sys.path.insert(0,str(perf))
import inference_adk_31b_concurrency_canary as policy
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=read(perf/'research/inference_adk_31b_qualified_native10m_20261017_v1.json');prepared=art/'31b32k_concurrency2_canary_v2';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
ref=d.parent/'31b_b1_native_reference_v1';spec.update(prepared=str(prepared),campaign_driver=str(perf/'inference_adk_31b_concurrency_canary.py'),campaign_driver_sha256=sha(perf/'inference_adk_31b_concurrency_canary.py'),independent_request_concurrency=2,b1_reference=dict(manifest=str(ref/'manifest.json'),outputs=str(ref/'outputs.jsonl'),grades=str(ref/'grades.jsonl'),sha256={str(ref/n):sha(ref/n) for n in ('manifest.json','outputs.jsonl','grades.jsonl')}));spec['overrides']['port']=20330
baseline=d/'31b_qualified_native10m_closed_audit_v1.json';assert read(baseline)['valid_real_600second_actor_window'];log=d/'31b_qualified_native10m_native_server_v1.log';match=re.search(r'GPU KV cache size: ([0-9,]+) tokens',log.read_text());assert match;capacity=int(match[1].replace(',',''));assert capacity>=2*32768
spec['contract']='Bounded retry afterzero-HTTP schemafailure; onlycontrollerpromptfieldcorrected fromE2B requests to31B reference_requests, actualinputleaf CPUpreflight added beforeadmission. Short native31B two-independent-request qualitycanary, not newMirage/fullfunctional/speed/final600s. QualifiednativePP6 B1 full1501/1458correct reference and actual600s metrics reused, no nativebaseline rerun. Currentbaseline49completedcalls:48.265decode tokens/s,7019.54prefill tokens/s, completedrequestdecode ~71% of600s. RecordedKV capacity146092tokens allows2full32768request budgets; thisis capacityevidence not a quality/performance guarantee. Preserve originalW4A16QAT/BF16/KVauto/TP1PP6/DP1/canonical0-5/seed42/.8/APCoff/maxseq6/chunk2048/compileddefaults/noFastprefill and all source/model/precision settings. Change onlyhost HTTP in-flight concurrency from1to2. OriginalGSM828-833 andHuman126-131 companions, unchanged512/1024naturalgreedy42/noLP, two repeats atmost24responses. Compareagainstall qualifiedB1referencegrades, including new1458correctunion; rawcache0/preempt0/actualcanonicalNVMLPPworker identities andstabletokens/text/finish repeatsrequired. Retainthreadpartialresponses beforevalidation/CPUgrading; stopfirst pairedloss/repeatinstability, no remainingcorpus/history/final600s automaticallyadmitted. B6failedpolicy remainsbinding anddoesnotapproveB2. Onlyifsmallcanarypasses consider matched18longhistories and full1501sameconcurrency. SevenCPUcases plusactualfullcontract/frozen normalizer/Docker/privatecompilecache checks beforeadmission. Reusevalidated2173fileclosednativecompilerseed independently, no livecache mutation. All0-5exclusive/GPU6excluded/22CPU195GiB/Docker16CPU64GiB/600sbound. Current31Bsoftcapscreen/E2Buni queueservedfirst; no runningworker/source interruption. Selectednative schedulingonly, not fullpersistentmegakernel.'
path=perf/'research/inference_adk_31b_concurrency2_canary_20261017_v2.json'
if path.exists():assert read(path)==spec
else:path.write_text(json.dumps(spec,indent=2)+'\n')
cache=policy.contract(spec);assert len(cache['files'])==2173
# Exercise the actual input-loading leaf with this exact31B spec. Only GPU
# identity/metrics and the first two outgoing HTTP calls are intercepted.
leafdir=pathlib.Path(tempfile.mkdtemp(prefix='31b-concurrency2-leaf-CPU-',dir=art/'preparation'));payloads=[];barrier=threading.Barrier(2)
class StopBeforeHTTP(Exception):pass
saved_post=policy.post;saved_workers=policy.b1.actual_workers;saved_urlopen=policy.urlopen
try:
 policy.b1.actual_workers=lambda uuids:[]
 policy.urlopen=lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="CPU_fixture"} 0\n')
 def stop(port,route,payload):payloads.append(payload);barrier.wait(timeout=5);raise StopBeforeHTTP('CPU intercept, no model response')
 policy.post=stop
 try:policy.screen([],dict(model=spec['overrides']['model'],port=20330),leafdir,None,clock=lambda:0.,spec=spec)
 except StopBeforeHTTP:pass
 else:raise AssertionError('CPU leaf must stop before any response')
finally:policy.post=saved_post;policy.b1.actual_workers=saved_workers;policy.urlopen=saved_urlopen
public={(r['dataset'],r['index']):r for r in map(json.loads,pathlib.Path(spec['reference_requests']).read_text().splitlines())}
assert len(payloads)==2 and sorted(p['prompt'] for p in payloads)==sorted(public['gsm8k',i]['prompt_token_ids'] for i in [828,829])
assert all(p['max_tokens']==512 and p['seed']==42 and p['temperature']==0 and 'logprobs' not in p for p in payloads)
(d/'31b_concurrency2_real_input_leaf_CPU_v2.json').write_text(json.dumps(dict(passed=True,model_startups=0,HTTP_requests_sent=0,model_responses=0,real_spec_reference_requests_read=True,real_first_pair_payloads_verified=2,fake_model_replies=0,scope='Actual screen input-loader and firsttwo outgoingpayloads executed with real31Bspec and fullcanonical1501/referencecache. Identity/metric fixtures are CPU-only; post raises beforeHTTP, no fake outputs/grades. Thiscatches priorKeyError beforeGPUstartup.'),indent=2)+'\n')
workspace=pathlib.Path(tempfile.mkdtemp(prefix='31b-concurrency2-CPU-',dir=art/'preparation'));sys.path.insert(0,str(prepared));raw=read(prepared/'run-config.json');copied=[];checks=[]
def boundary(args,settings,configure):
 loader=importlib.util.spec_from_file_location('31b_concurrency2_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);configure(benchmark);c=benchmark.normalize(raw|settings['overrides'],prepared);original_copy=policy.qualified.shutil.copyfile
 try:
  policy.qualified.shutil.copyfile=lambda src,dst:copied.append((src,dst));command=benchmark.docker_command(c,prepared,workspace,'CPU_NO_ENGINE')
 finally:policy.qualified.shutil.copyfile=original_copy
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,1,6,1,.8)
 assert c['native_vllm_python']=='/usr/bin/python3' and 'CUDA_VISIBLE_DEVICES='+','.join(settings['serving_gpu_uuids']) in command and '--worker-cls' not in c['vllm_extra_args'] and '--enforce-eager' not in c['vllm_extra_args'] and len(copied)==2173
 assert all(pathlib.Path(a).is_relative_to(pathlib.Path(spec['compile_cache']['directory'])) and pathlib.Path(b).is_relative_to(workspace) for a,b in copied)
 checks.append(dict(actual_controller_contract_normalizer_Docker=True,private_cache_copy_calls=len(copied),model_leaf_not_executed=True))
policy.native.run=boundary;policy.run(SimpleNamespace(spec=path,output=workspace/'out'),spec);assert len(checks)==1
with socket.socket() as port:assert port.connect_ex(('127.0.0.1',20330))!=0
proof=dict(passed=True,model_startups=0,CPU_regression_cases=7,spec_sha256=sha(path),driver_sha256=spec['campaign_driver_sha256'],native_B1_qualified_correct_cases=1458,native_KV_cache_capacity_tokens=capacity,native_600s_audit_sha256=sha(baseline),native_KV_capacity_source_sha256=sha(log),checks=checks,real_input_leaf_CPU_proof='31b_concurrency2_real_input_leaf_CPU_v2.json',CPU_schema_regression=dict(before_fix_failed=4,before_fix_passed=3,after_fix_passed=7),scope='SevenCPUtests verifyreal two-thread concurrency, originalnaturalcaps, firstloss/repeat/cachedwork rejection, partialresponse retention andqualifiedB1referenceunion binding. FullactualCPUcontract/config/Docker/2173cachecopydestinations validated. NativeB1qualification cannotapproveB2; noGPUquality/performanceclaim until boundedcanary.')
(d/'31b_concurrency2_canary_controller_CPU_v2.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
