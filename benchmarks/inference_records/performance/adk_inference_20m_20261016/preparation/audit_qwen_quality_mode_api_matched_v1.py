import hashlib,json,math,pathlib,subprocess,sys
import torch
from safetensors import safe_open
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_adk_metrics import parse_metrics
from inference_adk_qwen_matched import POLICIES,compare,metric_delta
from inference_adk_request_screen import matched
from inference_mirage_qwen_causal import counter_delta
from inference_adk_mtp_work import work as mtp_work
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-quality-mode-api-matched-native030-20261016-v1';specpath=root/'benchmarks/training_perf/research/inference_adk_qwen_quality_mode_api_matched_20261016_v1.json';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=load(specpath);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
from inference_adk_qwen_quality_mode_matched import contract
contract(spec)
for path,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(path))==digest
run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);folder=run/'eager_matched';declared=load(folder/'comparison.json');data=load(pathlib.Path(spec['data']));phases={};sources=[job/'receipt.json',specpath,folder/'comparison.json'];execution={}
for phase,enabled in [('native_before',False),('mirage',True),('native_after',False)]:
 directory=folder/phase/'matched_screen';requests=[json.loads(s) for s in (directory/'requests.jsonl').read_text().splitlines()];responses=[json.loads(s) for s in (directory/'responses.jsonl').read_text().splitlines()]
 assert len(requests)==len(responses)==55
 for request,response in zip(requests,responses,strict=True):
  assert (request['policy'],request['session'],request['turn'])==(response['policy'],response['session'],response['turn'])
  p=request['payload'];assert p['prompt']==data['sessions'][request['session']]['turns'][request['turn']]['prompt_token_ids']
  assert p['max_tokens']==p['min_tokens']==128 and p['ignore_eos'] and not p['add_special_tokens']
  assert len(response['reply']['choices'][0]['token_ids'])==128 and response['reply']['usage']['prompt_tokens']==len(p['prompt'])
  policy=POLICIES[0][1] if request['policy']=='warmup' else dict(POLICIES)[request['policy']]
  assert p==dict(model=spec['overrides']['model'],prompt=data['sessions'][request['session']]['turns'][request['turn']]['prompt_token_ids'],add_special_tokens=False,max_tokens=128,min_tokens=128,ignore_eos=True,return_token_ids=True,return_tokens_as_token_ids=True,logprobs=5,**policy)
  assert response['reply']['usage']['prompt_tokens_details']['cached_tokens']==0
  assert response['after_ns']>response['before_ns']
 before=load(folder/(phase+'_before.rpc.json'))['results'];after=load(folder/(phase+'_after.rpc.json'))['results']
 for rows in (before,after):
  assert len(rows)==6 and {r['uuid'] for r in rows}=={u.removeprefix('GPU-') for u in spec['serving_gpu_uuids']}
  for row in rows:assert row['uuid']==spec['serving_gpu_uuids'][row['rank']].removeprefix('GPU-') and row['enabled'] is enabled and row['worker_class']=='QwenMirageQualityWorker'
 delta=counter_delta({r['uuid']:r['hits'] for r in before},{r['uuid']:r['hits'] for r in after});assert all(v>0 for v in delta.values()) if enabled else not any(delta.values());execution[phase]=delta
 phase_rows={}
 for number,(name,_) in enumerate(POLICIES):
  policy_path=directory/(name+'.json');sources.append(policy_path);value=load(policy_path);rows=value['responses'];assert [(r['session'],r['turn']) for r in rows]==[(i,t) for t in range(3) for i in range(6)]
  assert math.isfinite(value['wall_seconds']) and value['wall_seconds']>0 and value['wall_seconds']>=(rows[-1]['after_ns']-rows[0]['before_ns'])/1e9-.001
  assert value['mtp']==metric_delta(value['metrics_before'],value['metrics_after']);phase_rows[name]=value
  raw_before=parse_metrics(load(directory/f'metrics-{number*2:02d}.json')['raw']);raw_after=parse_metrics(load(directory/f'metrics-{number*2+1:02d}.json')['raw'])
  assert mtp_work(raw_before,raw_after)==mtp_work(value['metrics_before'],value['metrics_after'])
  assert rows==[{k:v for k,v in r.items() if k!='policy'} for r in responses if r['policy']==name]
 scrapes=list(directory.glob('metrics-*.json'));assert len(scrapes)==6
 for path in scrapes:
  values=load(path);parsed=parse_metrics(values['raw']);assert parsed.keys()==values['metrics'].keys() and all(v==values['metrics'][k] or math.isnan(v) and math.isnan(values['metrics'][k]) for k,v in parsed.items());preemptions=[v for k,v in parsed.items() if k.startswith('vllm:num_preemptions_total{')];assert preemptions and all(v==0 for v in preemptions)
 phases[phase]=phase_rows;sources += [directory/'requests.jsonl',directory/'responses.jsonl',*scrapes,folder/(phase+'_before.rpc.json'),folder/(phase+'_after.rpc.json')]
comparisons={name:compare(phases['native_before'][name],phases['mirage'][name],phases['native_after'][name]) for name,_ in POLICIES}
MTP_work={phase:{name:mtp_work(r['metrics_before'],r['metrics_after']) for name,r in values.items()} for phase,values in phases.items()}
MTP_equal={name:MTP_work['native_before'][name]==MTP_work['mirage'][name]==MTP_work['native_after'][name] for name,_ in POLICIES}
assert declared['comparisons']==comparisons and declared['device_counter_delta']==execution
assert all(r['frozen_model_screen_passed'] for r in comparisons.values())
positive=all(r['conservative_gain']>1 for r in comparisons.values());assert declared['positive_gain_in_all_policies']==positive
for phase in ('mirage','native_after'):
 for name,_ in POLICIES:
  for a,b in zip(phases['native_before'][name]['responses'],phases[phase][name]['responses'],strict=True):
   assert a['reply']['choices'][0]['text']==b['reply']['choices'][0]['text'] and a['reply']['choices'][0]['finish_reason']==b['reply']['choices'][0]['finish_reason']
model=pathlib.Path(spec['overrides']['model_dir']);index=load(model/'model.safetensors.index.json')['weight_map'];weight_cache={};audits=[];tensor_hashes={}
def tensor(key):
 with safe_open(str(model/index[key]),framework='pt',device='cpu') as source:return source.get_tensor(key)
def checkpoint(prefix,columns):
 keys=[prefix.replace('gate_up_proj',name) for name in ('gate_proj','up_proj')] if prefix.endswith('gate_up_proj') else [prefix]
 if prefix not in weight_cache:
  scales=[];digest=hashlib.sha256();sizes=[]
  for key in keys:
   with safe_open(str(model/index[key+'.weight']),framework='pt',device='cpu') as source:
    view=source.get_slice(key+'.weight');shape=view.get_shape();sizes.append(shape[0])
    for start in range(0,shape[0],512):digest.update(view[start:start+512].contiguous().view(torch.uint8).numpy().tobytes())
   scales.append(tensor(key+'.weight_scale_inv').float())
  scale=torch.cat(scales,dim=0);weight_cache[prefix]=dict(scale=scale,sizes=sizes,weight_sha256=digest.hexdigest(),scale_sha256=hashlib.sha256(scale.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
 saved=weight_cache[prefix];weights=[]
 for column in columns.tolist():
  key=keys[0]
  if len(keys)==2 and column>=saved['sizes'][0]:key=keys[1];column-=saved['sizes'][0]
  with safe_open(str(model/index[key+'.weight']),framework='pt',device='cpu') as source:weights.append(source.get_slice(key+'.weight')[column:column+1])
 return torch.cat(weights,dim=0),saved
reports=list((run/'mirage/actual_inputs').glob('gpu-*/report.json'));assert len(reports)==6;active_count=0
for path in reports:
 report=load(path);before=load(run/'mirage/before'/path.parent.name/'report.json');after=load(run/'mirage/after'/path.parent.name/'report.json')
 assert report['audit'] and report['uuid']==spec['serving_gpu_uuids'][report['rank']].removeprefix('GPU-')
 active={name for name,value in after['hits'].items() if value>before['hits'][name]};rows=[r for r in report['layers'] if 'native_BF16_identical' in r];assert {r['name'] for r in rows}==active
 active_count+=len(active)
 assert sum(after['hits'][k]-before['hits'][k] for k in active)==execution['mirage'][report['uuid']]
 for row in rows:
  assert row['native_BF16_identical'] and row['finite'] and row['record']['cold_speedup']>=1.1
  p=path.parent/(row['name'].replace(':','_')+'.pt');values=torch.load(p,weights_only=True,map_location='cpu');a,sa=values['a'],values['a_scale'];native,candidate=values['native'],values['candidate'];m,n,k=row['shape']
  assert a.shape==(m,k) and sa.shape==(m,k//128) and native.shape==candidate.shape==(m,n) and torch.equal(native.view(torch.int16),candidate.view(torch.int16)) and torch.isfinite(candidate).all()
  prefix=row['name'].split(':')[1].replace('language_model.model.','model.language_model.',1);w,saved=checkpoint(prefix,values['columns']);assert saved['weight_sha256']==row['weight']['weight_sha256'] and saved['scale_sha256']==row['weight']['scale_sha256']
  represented=a.float().double()*sa.double().repeat_interleave(128,dim=1);expected=represented@(w.float().double()*saved['scale'][values['columns']//128].double().repeat_interleave(128,dim=1)).t()
  error=(expected-values['reference']).abs().max().item();assert error<=1e-8
  delta=candidate[:,values['columns']].double()-expected;rel=(delta.norm()/expected.norm().clamp_min(1e-30)).item();rms=(delta.abs().max()/expected.square().mean().sqrt().clamp_min(1e-30)).item();assert rel<=.01 and rms<=.1
  audits.append(dict(uuid=report['uuid'],name=row['name'],original_loaded_weight_and_scale_hash_match=True,native_BF16_bit_identical=True,CPU_F64_relative_l2=rel,CPU_F64_max_error_over_reference_rms=rms,original_checkpoint_GPU_reference_max_abs_error=error));tensor_hashes[str(p)]=sha(p)
 sources.append(path)
assert len(audits)==active_count and active_count>0
c=load(run/'server_config.json');assert '--enforce-eager' in c['vllm_extra_args'] and (c['tensor_parallel'],c['pipeline_parallel'],c['context_length'])==(1,6,32768)
flags=c['vllm_extra_args'];assert '--no-enable-prefix-caching' in flags and '--enable-prefix-caching' not in flags and flags[flags.index('--seed')+1]=='42' and '--async-scheduling' in flags and flags[flags.index('--dtype')+1]=='bfloat16'
relative=pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=d/'qwen_quality_mode_native_server_v1.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
lines=[l for l in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in l];assert lines and all(all(v in l for v in ['seed=42,','tensor_parallel_size=1,','pipeline_parallel_size=6,','dtype=torch.bfloat16,','max_seq_len=32768,','enable_prefix_caching=False,']) for l in lines);sources.extend([log,run/'server_config.json',pathlib.Path(__file__),root/'benchmarks/training_perf/inference_adk_mtp_work.py'])
result=dict(completed=True,promoted=False,eager_API_matched_screen_passed=True,positive_gain_in_all_policies=positive,full_functional_quality_qualified=False,final_600second_comparison=False,
 matched_request_and_aggregate_MTP_work=all(MTP_equal.values()),positive_gain_with_equal_aggregate_MTP_work=positive and all(MTP_equal.values()),MTP_work_equal_by_policy=MTP_equal,actual_MTP_work=MTP_work,
 measured_responses=162,warmup_responses=3,comparisons=comparisons,device_counter_delta=execution,actual_input_audited_states=active_count,actual_inputs=audits,actual_tensor_files_sha256=tensor_hashes,
 queue_wall_seconds=receipt['wall_seconds'],phase_policy_wall_seconds={phase:{name:v['wall_seconds'] for name,v in rows.items()} for phase,rows in phases.items()},source_sha256={str(p):sha(p) for p in sources},
 scope='Original FP8 checkpoint, xhigh/MTP4/FP32SSM/BF16KV/32K and frozen quality engine42/APCoff/async/eager settings. All162matched real-history responses pass frozen IDs/text/finish/top5/5e-4/cache0/MTP4/zero-preemption gates. Nativezero/candidatepositive every stage. Every observed active modified weight/scale tensor independently matches original checkpoint byte hashes; each complete native/candidate BF16 output matches and seven original checkpoint rows reconstruct FP64 reference perstate. Actual proposaliterations/drafttokens/acceptedtokens/allfouracceptedpositions must also match in aggregate perpolicy before kernel-speed attribution; mismatch stays explicit and precludes that claim. Per-request proposal traces were not captured. Gain is instrumented same-engine eagerAPI native brackets, not compiled defaults, full functional/API corpus or final600s actor comparison. Frozen MP0 fullquality continuation is separate and unchanged; no full persistent megakernel.')
(d/'qwen_quality_mode_api_matched_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['eager_API_matched_screen_passed','positive_gain_in_all_policies','matched_request_and_aggregate_MTP_work','comparisons','actual_input_audited_states','queue_wall_seconds']},indent=2))
