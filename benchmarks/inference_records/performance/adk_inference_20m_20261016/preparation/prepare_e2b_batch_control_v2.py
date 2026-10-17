import hashlib,importlib.util,json,pathlib,shutil,subprocess,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
sys.path.insert(0,str(perf));import inference_adk_e2b_batch_control as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=json.loads((perf/'research/inference_adk_e2b_api_functional_20261016_v1.json').read_text());prepared=art/'e2b32k_batch_control_v2';prepared.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=pathlib.Path(spec['prepared'])/name;assert sha(source)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert sha(target)==digest
 else:shutil.copyfile(source,target)
spec['prepared']=str(prepared);spec['overrides'].update(gpu_memory_utilization=.8,port=20314)
spec.update(campaign_driver=str(perf/'inference_adk_e2b_batch_control.py'),campaign_driver_sha256=sha(perf/'inference_adk_e2b_batch_control.py'))
spec['overrides']['vllm_extra_args'].append('--enforce-eager')
spec['contract']='V2 nativeEAGER configuration only: compiledAPI same0.8memory/actualoriginalB6companion control failed408inall4phases, serialrepeatedexactly butbatchedonly3of6sequencesexact. Preservefailedcontrol and original1501reference. Onlyenforce-eagerflagadded; allprecision/seed/caps/inputs/UUIDorder unchanged. Six-casecanarycannotqualifyfullcorpus; nofullrununtilcheapqualityscreen passes. Bounded E2B native API batch isolation after fullfunctional gate stoppedat30examples due originalstock-correct GSM8K408. Reuse alloriginal1501prompt/output/grade/hash contracts, no native regeneration. Select its exact original offlineB6companion batch396/402/408/414/420/426, samephysicalGPU0 sticky inversePCIrank. SAMEloaded nativeDP6engine, original0.8memory/BF16/autoBF16KV/max32K/max6seq/chunk2048/APCoff/fastprefillOFF; serial_before/batchfirst/serialafter/batchrepeat unchanged512naturalstopgreedy42, optionaltop5logs retained. BatchedAPI usesexactsame6originalprompts inoneHTTPpayload; no referenceanswers/tests inpayload. Exact withinmode repeats/top5/cache/aggregate promptoutputwork/zero preemptions gated; perexample quality againstretainedreference afteroutput only. Partial6case resultcannot qualifyfullquality or speed. Server differsfromoriginalofflineMP0, and0.8freshengine differsfromprior0.9engine, so attributeonlysameengine batchshape differences, notmemoryeffectorconcurrencyalone. CPUactualCompletionRequest batchedschema check, actualfullcontroller/frozennormalizer/Dockerargs andoriginalreferences first; choicecount/index/usage/cache/cap regressionpassed. All0-5reserved/exclude6, noMirage/final600s/largecontextpromotion. Bound600squeue22CPU195GiB/Docker16CPU64GiB, preserveoldfailure/sources.'
path=perf/'research/inference_adk_e2b_batch_control_20261016_v2.json';path.write_text(json.dumps(spec,indent=2)+'\n');context=controller.contract(spec)
inputs=context[1];original=[r for r in inputs if r['dataset']=='gsm8k' and r['index']%6==0];position=next(i for i,r in enumerate(original) if r['index']==408);batch=original[position//6*6:position//6*6+6];assert [r['index'] for r in batch]==[396,402,408,414,420,426]
payload=dict(model=spec['overrides']['model'],prompt=[r['prompt_token_ids'] for r in batch],add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5)
program='''import json,pathlib
try:from vllm.entrypoints.openai.completion.protocol import CompletionRequest
except ImportError:from vllm.entrypoints.openai.protocol import CompletionRequest
payload=PAYLOAD;body=CompletionRequest.model_validate(payload);assert body.prompt==payload['prompt'] and len(body.prompt)==6
print(json.dumps(dict(installed_schema=CompletionRequest.__module__,batched_prompt_rows=len(body.prompt),max_tokens=body.max_tokens,seed=body.seed)))
'''.replace('PAYLOAD',repr(payload))
result=subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1',spec['image'],'-'],input=program,text=True,check=True,capture_output=True)
schema=json.loads(result.stdout.strip().splitlines()[-1]);sys.path.insert(0,str(prepared));base=json.loads((prepared/'run-config.json').read_text());checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('e2b_batch_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_ENGINE'),'CPU_NO_ENGINE')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['gpu_memory_utilization'])==(10,32768,24576,1,1,6,.8)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 flags=c['vllm_extra_args'];assert '--enforce-eager' in flags and '--no-enable-prefix-caching' in flags and '--kv-sharing-fast-prefill' not in flags and '--worker-cls' not in flags
 checks.append(dict(actual_frozen_normalizer=True,actual_Docker_arguments=True,port=c['port'],visible_gpu_uuids=spec['serving_gpu_uuids'],original_batch_indices=[r['index'] for r in batch]))
controller.native.run=boundary;controller.run(SimpleNamespace(spec=path,output=pathlib.Path(tempfile.mkdtemp(prefix='e2b-batch-cpu-'))/'controller'),spec);assert len(checks)==1
proof=dict(passed=True,model_startups=0,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),phases=checks,actual_API_schema=schema,original_full_reference_contract_validated=True,
 scope='Actual original full-corpus reference checks; exact installed CompletionRequest accepts original six token-ID prompts; full controller/normalizer/Docker argv. GPU startup/results explicitly stubbed; no APIserving/modelquality/performance evidence. Separate choice identity/work regression passes.')
(d/'e2b_batch_control_controller_cpu_v2.json').write_text(json.dumps(proof,indent=2)+'\n');shutil.copyfile(pathlib.Path(__file__),d/pathlib.Path(__file__).name);print(json.dumps(proof))
