import hashlib,json,pathlib,sys
import torch
from safetensors import safe_open
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_adk_metrics import parse_metrics
from inference_adk_qwen_matched import POLICIES,compare,metric_delta
from inference_adk_request_screen import matched
from inference_mirage_qwen_causal import counter_delta
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-eager-api-matched-native030-20261016-v1';specpath=root/'benchmarks/training_perf/research/inference_adk_qwen_eager_api_matched_20261016_v1.json';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=load(specpath);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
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
  assert all(p[k]==v for k,v in policy.items())
 before=load(folder/(phase+'_before.rpc.json'))['results'];after=load(folder/(phase+'_after.rpc.json'))['results']
 for rows in (before,after):
  assert len(rows)==6 and {r['uuid'] for r in rows}=={u.removeprefix('GPU-') for u in spec['serving_gpu_uuids']}
  for row in rows:assert row['uuid']==spec['serving_gpu_uuids'][row['rank']].removeprefix('GPU-') and row['enabled'] is enabled and row['worker_class']=='QwenMirageQualityWorker'
 delta=counter_delta({r['uuid']:r['hits'] for r in before},{r['uuid']:r['hits'] for r in after});assert all(v>0 for v in delta.values()) if enabled else not any(delta.values());execution[phase]=delta
 phase_rows={}
 for name,_ in POLICIES:
  value=load(directory/(name+'.json'));rows=value['responses'];assert len(rows)==18 and {(r['session'],r['turn']) for r in rows}=={(i,t) for i in range(6) for t in range(3)}
  assert value['mtp']==metric_delta(value['metrics_before'],value['metrics_after']);phase_rows[name]=value
  assert rows==[{k:v for k,v in r.items() if k!='policy'} for r in responses if r['policy']==name]
 scrapes=list(directory.glob('metrics-*.json'));assert len(scrapes)==6
 for path in scrapes:
  values=load(path);assert parse_metrics(values['raw'])==values['metrics'];assert sum(v for k,v in values['metrics'].items() if k.startswith('vllm:num_preemptions_total{'))==0
 phases[phase]=phase_rows;sources += [directory/'requests.jsonl',directory/'responses.jsonl',*scrapes,folder/(phase+'_before.rpc.json'),folder/(phase+'_after.rpc.json')]
comparisons={name:compare(phases['native_before'][name],phases['mirage'][name],phases['native_after'][name]) for name,_ in POLICIES}
assert declared['comparisons']==comparisons and declared['device_counter_delta']==execution and declared['positive_gain_in_all_policies']
assert all(r['frozen_model_screen_passed'] and r['conservative_gain']>1 for r in comparisons.values())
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
reports=list((run/'mirage/actual_inputs').glob('gpu-*/report.json'));assert len(reports)==6
for path in reports:
 report=load(path);before=load(run/'mirage/before'/path.parent.name/'report.json');after=load(run/'mirage/after'/path.parent.name/'report.json')
 assert report['audit'] and report['uuid']==spec['serving_gpu_uuids'][report['rank']].removeprefix('GPU-')
 active={name for name,value in after['hits'].items() if value>before['hits'][name]};rows=[r for r in report['layers'] if 'native_BF16_identical' in r];assert {r['name'] for r in rows}==active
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
assert len(audits)==96
c=load(run/'server_config.json');assert '--enforce-eager' in c['vllm_extra_args'] and (c['tensor_parallel'],c['pipeline_parallel'],c['context_length'])==(1,6,32768)
result=dict(completed=True,promoted=False,eager_API_matched_screen_passed=True,positive_gain_in_all_policies=True,full_functional_quality_qualified=False,final_600second_comparison=False,
 measured_responses=162,warmup_responses=3,comparisons=comparisons,device_counter_delta=execution,actual_input_audited_states=96,actual_inputs=audits,actual_tensor_files_sha256=tensor_hashes,
 queue_wall_seconds=receipt['wall_seconds'],phase_policy_wall_seconds={phase:{name:v['wall_seconds'] for name,v in rows.items()} for phase,rows in phases.items()},source_sha256={str(p):sha(p) for p in sources},
 scope='Original FP8 checkpoint, xhigh/MTP4/FP32SSM/BF16KV/32K, explicit eager API with qualified RPC selectors and APCon. All162matched real-history responses pass frozen IDs/top5/5e-4/cachework/MTP4/zero-preemption gates. Nativezero/candidatepositive every stage. All96modified active weight/scale tensors independently match original checkpoint byte hashes; every full native/candidate BF16 output matches, seven original checkpoint rows reconstruct FP64 reference perstate. Gain is instrumented same-engine eager API native brackets, not compiled defaults, full functional quality or final600s actor comparison. Existing quality shards retain APCoff/eager scope; no full persistent megakernel.')
(d/'qwen_eager_api_matched_closed_audit_v1.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['eager_API_matched_screen_passed','comparisons','actual_input_audited_states','queue_wall_seconds']},indent=2))
