import hashlib,importlib.util,json,pathlib,shutil,sys,tempfile
from types import SimpleNamespace
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';sys.path.insert(0,str(perf));import inference_adk_e2b_functional as controller
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((perf/'research/inference_adk_e2b_uncached_concurrency_20261016_v1.json').read_text())
old=pathlib.Path(spec['prepared']);prepared=art/'e2b32k_api_functional_v1';prepared.mkdir(exist_ok=False)
for name,digest in spec['prepared_sources_sha256'].items():
 p=old/name;assert sha(p)==digest;target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
spec.update(prepared=str(prepared));spec['overrides']['port']=20291
quality=json.loads((perf/'research/inference_e2b_full_quality_20261015.json').read_text());spec['datasets']=quality['datasets'];spec['docker_image']=quality['docker_image'];spec['shards']=17
reference=pathlib.Path(quality['generation_output']);assert json.loads((reference/'completion.json').read_text())['generation_complete']
grades=root/'benchmarks/inference_records/performance/mirage_20261015/gemma-e2b-full-quality-grade-20261015-v1/worker/stock.jsonl'
expected={(r['name'],i) for r in spec['datasets'] for i in range(r['count'])};rows=[];reference_files=[reference/'completion.json',grades]
for replica in range(6):
 p=reference/f'stock-gpu{replica}';provenance=json.loads((p/'provenance.json').read_text());config=provenance['config']
 assert provenance['CUDA_VISIBLE_DEVICES']==controller.native.UUIDS[replica] and provenance['VLLM_ENABLE_V1_MULTIPROCESSING']=='0'
 assert config['dtype']=='bfloat16' and config['kv_cache_dtype']=='auto' and config['max_model_len']==32768 and not config['enable_prefix_caching'] and not config['kv_sharing_fast_prefill']
 assert provenance['versions']==dict(vllm='0.30.0',torch='2.13.0',transformers='5.17.0')
 model=pathlib.Path(config['model']);assert sha(model/'config.json')==provenance['model_config_sha256']
 for row in provenance['weights']:
  f=model/row['name'];assert f.stat().st_size==row['bytes'] and f.stat().st_mtime_ns==row['mtime_ns']
 for line in (p/'requests.jsonl').open():
  row=json.loads(line);assert row['index']%6==replica
  rows.append({k:row[k] for k in ('dataset','index','prompt_token_ids')})
 reference_files += [p/name for name in ('requests.jsonl','outputs.jsonl','provenance.json')]
assert len(rows)==1501 and {(r['dataset'],r['index']) for r in rows}==expected
inputs=art/'preparation/e2b_api_functional_original_prompts_v1.jsonl';inputs.write_text(''.join(json.dumps(r)+'\n' for r in rows));reference_files.append(inputs)
spec.update(reference_generation=str(reference),reference_grades=str(grades),requests=str(inputs),reference_sha256={str(p):sha(p) for p in reference_files},
 serving_gpu_uuids=[controller.native.UUIDS[i] for i in (2,3,4,0,1,5)],campaign_driver=str(perf/'inference_adk_e2b_functional.py'),campaign_driver_sha256=sha(perf/'inference_adk_e2b_functional.py'))
prerequisite=d/'e2b_uncached_concurrency_closed_audit_v1.json';spec.update(prerequisite=str(prerequisite),prerequisite_sha256=sha(prerequisite))
for key in ('screen','data','data_sha256'):spec.pop(key)
spec['contract']='Native E2B originalBF16/autoBF16KV/32K/fastprefillOFF/APCOFF DP6 same compiledv0.30image. Prior72response serial-concurrent-repeat screen passed4.8926x aggregate; now original full1501 natural-stop corpus with frozen512math/1024code/128retrieval greedy42 policy and NO stock-correct losses. Reuse complete unchanged stock output/prompt/grade hashes, all1501; no native regeneration or duplicate successful reference sandboxing. Same physical GPU per original example via explicit PCIorder UUIDs and sticky inverse-rank mapping. First coprime17-way shard coversall6physicalGPUs; failfastonfirstpairedloss; onlycanarypassallowsremaining16shardsin SAME loadedengine. Partialcannotqualify; same fullqualitycriteria. CPUgradeonly aftermodeloutput; referenceanswers/tests neverinHTTPpayloads. NotMirage/final600secondperformance. Queueall0-5/exclude6 bound2400seconds22CPU195GiB; modelDocker16CPU64GiB, CPUcoderunner2CPU256MiB4s. Originalmetadataweightbytes/mtimeandconfig plusversion provenancechecked; baselinequality .8memory/offlineB6 differsfrom production .9/API B1, so fullqualitygate stillrequired.'
path=perf/'research/inference_adk_e2b_api_functional_20261016_v1.json';path.write_text(json.dumps(spec,indent=2)+'\n')
data,inputs_checked,outputs,scores=controller.contract(spec);assert len(inputs_checked)==len(outputs)==len(scores)==1501
base=json.loads((prepared/'run-config.json').read_text());sys.path.insert(0,str(prepared));checks=[]
def boundary(args,settings,configure):
 module=importlib.util.spec_from_file_location('e2b_functional_cpu',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(module);module.loader.exec_module(benchmark);configure(benchmark)
 c=benchmark.normalize(base|settings['overrides'],prepared);command=benchmark.docker_command(c,prepared,pathlib.Path('/CPU_NO_MODEL'),'CPU_NO_MODEL')
 assert (c['minutes'],c['context_length'],c['compaction_tokens'],c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'])==(10,32768,24576,1,1,6)
 assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and c['native_vllm_python']=='/usr/bin/python3'
 checks.append(dict(actual_normalizer=True,actual_Docker_arguments=True,port=c['port'],visible_gpu_uuids=spec['serving_gpu_uuids']))
 raise RuntimeError('CPU_BOUNDARY_NO_MODEL')
controller.native.run=boundary
try:controller.run(SimpleNamespace(spec=path,output=pathlib.Path(tempfile.mkdtemp())/'NO_ENGINE'),spec)
except RuntimeError as e:assert str(e)=='CPU_BOUNDARY_NO_MODEL'
else:raise AssertionError('Expected explicit CPU boundary')
proof=dict(passed=True,spec_sha256=sha(path),controller_sha256=sha(pathlib.Path(spec['campaign_driver'])),model_startups=0,
 full_original_prompts=1501,baseline_full_grades=1501,baseline_weights_metadata_match=True,max_prompt_tokens=max(len(r['prompt_token_ids']) for r in rows),
 all_prompts_with_original_generation_fit32K=all(len(r['prompt_token_ids'])+dict(gsm8k=512,humaneval=1024,retrieval=128)[r['dataset']]<=32768 for r in rows),
 canary_examples=sum(r['index']%17==0 for r in rows),canary_physical_gpus=sorted({r['index']%6 for r in rows if r['index']%17==0}),phases=checks,
 scope='Actual full retained corpus/output/grade hash and metadata checks plus full controller admission and frozen normalize/Docker boundary. Model boundary intentionally raises, no GPU/timing evidence. Dataset answers/tests stay host-side.')
assert proof['all_prompts_with_original_generation_fit32K'] and proof['canary_physical_gpus']==list(range(6))
(d/'e2b_api_functional_cpu_ready_v1.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))
