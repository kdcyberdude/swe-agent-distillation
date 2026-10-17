"""Freeze only private native observer/request inputs; never launch a worker."""
from pathlib import Path
import hashlib,json,shutil,sys
HERE=Path(__file__).parent.resolve();ROOT=HERE.parents[4]
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
PRE=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
OLD=Path('/alex/gemma_swe_artifacts/benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-mirage-functional-shard11-native030-20261016-v2')
QUALITY=ROOT/'benchmarks/training_perf/research/inference_mirage_qwen_functional_20261016_v2.json'
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def coverage(s):
 checks=dict(s['source_sha256'])
 for p,d in s['source_sha256'].items():checks[str(Path(p).resolve())]=d
 for p,d in checks.items():
  path=Path(p);found=False
  for m in s['mounts']:
   src,dst=Path(m['source']),Path(m['target'])
   if path==dst:a=src
   elif src.is_dir() and path.is_relative_to(dst):a=src/path.relative_to(dst)
   else:continue
   if a.is_file() and sha(a)==d:found=True;break
  if not found:raise ValueError('Pinned file unavailable in proposed container: '+p)
 return len(s['source_sha256'])
def prepare(bundle,output,label):
 if bundle.exists() or output.exists():raise ValueError('Choose new immutable private bundle/output')
 old_spec=json.loads(QUALITY.read_text());provenance=json.loads((OLD/'worker/generation/provenance.json').read_text());receipt=json.loads((OLD/'receipt.json').read_text())
 if receipt['exit_code'] or not receipt['finished_utc'] or provenance['config']!=old_spec['engine_config'] or provenance['spec_sha256']!=sha(QUALITY):raise ValueError('Closed exact quality native source required')
 contract=Path(old_spec['qwen']['qualification_contract'])
 if sha(contract)!=old_spec['qwen']['qualification_contract_sha256'] or json.loads(contract.read_text())['fixed']['chat_template']!={'enable_thinking':True,'reasoning_effort':'xhigh','preserve_thinking':True}:raise ValueError('Original xhigh reasoning contract required')
 request_path=OLD/'worker/generation/requests.jsonl';output_path=OLD/'worker/generation/outputs.jsonl'
 requests=[json.loads(l) for l in request_path.read_text().splitlines()];responses=[json.loads(l) for l in output_path.read_text().splitlines()]
 public={};references={}
 for seed in (42,43):
  rows=[r for r in requests if r['variant']=='native' and r['dataset']=='gsm8k' and r['seed']==seed][:6]
  if [r['index'] for r in rows]!=[11,43,75,107,139,171]:raise ValueError('Retained native batch changed')
  public[str(seed)]=[{k:r[k] for k in ('dataset','index','sampling','prompt_token_ids')} for r in rows]
  for r in rows:
   matches=[x for x in responses if x['variant']=='native' and x['dataset']==r['dataset'] and x['index']==r['index'] and x['seed']==seed]
   if len(matches)!=1:raise ValueError('Native control output must be unique')
   x=matches[0];references[f'{seed}:{r["index"]}']={k:x[k] for k in ('token_ids','raw_text','finish_reason')}
 bundle.mkdir(parents=True)
 for name in ('controller.py','worker.py','selection.py','qwen_mtp_gdn_schema_v8.py'):shutil.copy2(HERE/name,bundle/name)
 model_prepare=Path(old_spec['qwen']['prepare_completion']).resolve()
 if sha(model_prepare)!=old_spec['qwen']['prepare_completion_sha256'] or not json.loads(model_prepare.read_text())['verified']:raise ValueError('Official original model preparation receipt changed')
 config=dict(provenance['config']);config['worker_cls']='worker.NativeMTPGDNObserver'
 write(bundle/'inputs.json',{'config':config,'requests':public,'seeds':[42,43],'chat_template_kwargs':{'enable_thinking':True,'reasoning_effort':'xhigh','preserve_thinking':True}})
 write(bundle/'references.json',references)
 original=[QUALITY,OLD/'receipt.json',OLD/'worker/generation/completion.json',OLD/'worker/generation/provenance.json',request_path,output_path,contract]
 write(bundle/'retained_provenance.json',{'source_sha256':{str(p):sha(p) for p in original},'scope':'Only original public prompt IDs/sampling enter inference. Retained native trajectories are compared after generation; no answer/verifier/test data are inserted in prompts.','policy_change':'Only passive worker class; original engine precision/MTP/seed/cache/caps preserved','old_worker_class':provenance['config']['worker_cls']})
 native=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
 native_sources={'gdn':native/'model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py','fp8_utils':native/'model_executor/layers/quantization/utils/fp8_utils.py','custom_ops':native/'_custom_ops.py'}
 cache=ART/'qwen_native_compile_cache_seed_v1';cacheproof=PRE/'qwen_native_compile_cache_seed_cpu_v1.json';proof=json.loads(cacheproof.read_text())
 if not proof['passed'] or sha(cache/'manifest.json')!=proof['manifest_sha256'] or proof['image_id']!=IMAGE:raise ValueError('Closed native cache seed prerequisite changed')
 s={'schema':'native-qwen-postconv-capture/v10','queue_label':label,'image_id':IMAGE,'serving_gpu_uuids':old_spec['serving_gpu_uuids'],'resources':{'CPU':16,'RAM_GiB':64,'timeout_seconds':600},'bundle':str(bundle),'run_root':str(output),'container_name':'qwen-native-mtp5-'+label[-3:],'input_path':str(bundle/'inputs.json'),'reference_path':str(bundle/'references.json'),'original_engine_config':provenance['config'],'native_source_sha256':{k:sha(p) for k,p in native_sources.items()},'cache_seed':str(cache),'cache_manifest':str(cache/'manifest.json'),'source_sha256':{str(p):sha(p) for p in list(bundle.iterdir())+[cache/'manifest.json',cacheproof,model_prepare,Path(config['model'])/'config.json']},'observer_scope':'Layer0 actual post-conv S6/M5 and same layer0 original down projection speculativeM5, first capture only; no candidate kernels','request_seeds':[42,43],'natural_max_tokens':8192}
 model=Path(config['model']);s['model_prepare_path']=str(model_prepare)
 s['model_file_identity']={}
 for p in [model/'config.json',*model.glob('*.safetensors')]:
  st=p.stat();s['model_file_identity'][str(p)]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
 s['mounts']=[{'source':str(bundle),'target':str(bundle),'readonly':True},{'source':str(output),'target':str(output),'readonly':False},{'source':str(model.resolve()),'target':str(model),'readonly':True}]
 for path in (cache/'manifest.json',cacheproof,model_prepare):s['mounts'].append({'source':str(path),'target':str(path),'readonly':True})
 coverage(s);spec=bundle/'spec.json';write(spec,s)
 sys.path.insert(0,str(bundle));from controller import read_spec,command
 read_spec(spec,sha(spec));write(bundle/'unadmitted_command.json',{'command':command(s,spec,sha(spec)),'spec_sha256':sha(spec),'admitted':False});return spec
if __name__=='__main__':print(prepare(ART/'qwen_native_capture_candidate_v10',ART/'qwen_native_postconv_capture_v10','adk-qwen-native-postconv-mtp5-s6-20261017-v10'))
