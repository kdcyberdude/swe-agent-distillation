import hashlib,json,pathlib,sys
import torch
from safetensors import safe_open
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');specpath=root/'benchmarks/training_perf/research/inference_mirage_qwen_functional_20261016_v2.json';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=load(specpath);model=pathlib.Path(spec['engine_config']['model']);index=load(model/'model.safetensors.index.json')['weight_map'];weight_cache={}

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


def audit(shard):
 job=root/f'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-mirage-functional-shard{shard:02d}-native030-20261016-v2';receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];g=job/'worker/generation';completion=load(g/'completion.json');assert completion['completed'] and completion['spec_sha256']==sha(specpath)
 reports=list((g/'actual_inputs').glob('gpu-*/report.json'));assert len(reports)==6 and {load(p)['uuid'] for p in reports}=={u.removeprefix('GPU-') for u in spec['serving_gpu_uuids']};audits=[];sources=[job/'receipt.json',specpath,g/'completion.json'];tensors={}
 for path in reports:
  report=load(path);before=load(g/'before'/path.parent.name/'report.json');assert report['audit'] and report['uuid']==spec['serving_gpu_uuids'][report['rank']].removeprefix('GPU-')
  active={name for name,value in report['hits'].items() if value>before['hits'][name]};rows=[r for r in report['layers'] if 'native_BF16_identical' in r];assert {r['name'] for r in rows}==active and len(rows)==len(active)
  assert sum(report['hits'][k]-before['hits'][k] for k in active)==completion['device_counter_delta'][report['uuid']] and active
  for row in rows:
   assert row['native_BF16_identical'] and row['finite'] and row['record']['cold_speedup']>=1.1
   p=path.parent/(row['name'].replace(':','_')+'.pt');v=torch.load(p,weights_only=True,map_location='cpu');a,sa=v['a'],v['a_scale'];native,candidate=v['native'],v['candidate'];m,n,k=row['shape']
   assert a.shape==(m,k) and sa.shape==(m,k//128) and native.shape==candidate.shape==(m,n) and torch.equal(native.view(torch.int16),candidate.view(torch.int16)) and torch.isfinite(candidate).all()
   prefix=row['name'].split(':')[1].replace('language_model.model.','model.language_model.',1);w,saved=checkpoint(prefix,v['columns']);assert saved['weight_sha256']==row['weight']['weight_sha256'] and saved['scale_sha256']==row['weight']['scale_sha256']
   represented=a.float().double()*sa.double().repeat_interleave(128,dim=1);expected=represented@(w.float().double()*saved['scale'][v['columns']//128].double().repeat_interleave(128,dim=1)).t();difference=(expected-v['reference']).abs().max().item();assert difference<=1e-8
   delta=candidate[:,v['columns']].double()-expected;rel=(delta.norm()/expected.norm().clamp_min(1e-30)).item();rms=(delta.abs().max()/expected.square().mean().sqrt().clamp_min(1e-30)).item();assert rel<=.01 and rms<=.1
   audits.append(dict(uuid=report['uuid'],name=row['name'],native_BF16_bits_equal=True,original_checkpoint_weight_and_scale_hash_match=True,CPU_F64_relative_l2=rel,CPU_F64_max_error_over_reference_rms=rms,GPU_F64_reference_max_absolute_error=difference));tensors[str(p)]=sha(p)
  sources += [path,g/'before'/path.parent.name/'report.json']
 assert audits
 result=dict(completed=True,shard=shard,promoted=False,actual_active_bindings=len(audits),actual_inputs=audits,tensor_sha256=tensors,source_sha256={str(p):sha(p) for p in sources},scope='Independent CPU-only re-read of allactive realmodel snapshots. Whole loaded modifiedweight/scale hashes independently reconstructed from originalFP8checkpoint; full native/candidate BF16 output bit comparison; seven original checkpoint columns reconstruct FP64 and original .01/.1 limits. Originalqualityruns/bundle/sourcebytes unchanged. Only lastactualinputs peractivebinding, no general quality/speed guarantee; pairedfullcorpus grader remains separate.')
 d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';(d/f'qwen_functional_shard{shard:02d}_independent_inputs_audit_v2.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(shard=shard,actual_active_bindings=len(audits),original_weight_and_scale_hashes_passed=True,full_BF16_bit_comparisons_passed=True,CPU_F64_passed=True)),flush=True)

if __name__=='__main__':
 for shard in map(int,sys.argv[1:]):audit(shard)
