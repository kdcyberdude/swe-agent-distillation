import hashlib,json,pathlib,sys
import torch
sys.path.insert(0,'/tmp')
from audit_qwen_native_boundary_v3 import audit

root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-native-layer-snapshot-20261016-v1'
spec=root/'benchmarks/training_perf/research/inference_adk_qwen_native_layer_snapshot_20261016_v1.json'
result=audit(job,spec);phases={};sources={};summary=[]
for phase in ('native_before','native_after'):
 run=pathlib.Path(json.loads((job/'worker'/phase/'campaign_location.json').read_text())['directory'])
 workers=[json.loads(p.read_text()) for p in (run/'native_snapshot/workers').glob('gpu-*/report.json')]
 states={}
 for worker in workers:
  for row in worker['native_FP8_layers']:
   path=run/'native_snapshot/workers'/('gpu-'+worker['uuid'])/row['file'];values=torch.load(path,map_location='cpu',weights_only=True)
   assert set(values)=={'a','a_scale','output'} and row['last_rows']==839 and row['calls']==3
   n,k=row['shape'];assert values['a'].shape==(k,) and values['a_scale'].shape==(k//128,) and values['output'].shape==(n,)
   assert (values['a'].dtype,values['a_scale'].dtype,values['output'].dtype)==(torch.float8_e4m3fn,torch.float32,torch.bfloat16)
   for name,value in values.items():
    assert hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()==row['tensor_sha256'][name]
    assert torch.isfinite(value.float()).all()
   states[row['name']]=dict(row,rank=worker['rank'],uuid=worker['uuid'])
   sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
  states['buffers-rank'+str(worker['rank'])]=worker['native_buffers']
 assert len(states)==262;phases[phase]=states
 assert result['phases'][phase]['verified_API_head_identity']['call']==result['phases'][phase]['head_call_count']-1
 assert result['phases'][phase]['verified_API_head_identity']['row']==0
for name,a in phases['native_before'].items():
 b=phases['native_after'][name]
 if name.startswith('buffers-'):assert a==b;continue
 for field in ('rank','uuid','shape','last_rows','calls','last_order'):assert a[field]==b[field],(name,field)
 diff=[k for k in a['tensor_sha256'] if a['tensor_sha256'][k]!=b['tensor_sha256'][k]]
 summary.append(dict(name=name,rank=a['rank'],uuid=a['uuid'],last_order=a['last_order'],last_rows=a['last_rows'],calls=a['calls'],different_tensors=diff))
summary.sort(key=lambda r:(r['rank'],r['last_order']));changed=[r for r in summary if r['different_tensors']]
result.update(layer_tensor_files_sha256=sources,layer_rows=summary,projection_count=len(summary),different_projection_count=len(changed),first_observed_different_projection_row=changed[0] if changed else None,
 all_static_named_buffers_identical=True,layer_attribution_scope='Only last input row, its original F32 block scales and last native BF16 output row at each FP8 projection. Prior full tensors and dynamic conv/SSM states were not captured. This is the first observed row difference, not a GDN root-cause proof. Observed839 rows are actual final prefill chunk, with actual native logs recording816-token mamba alignment; 4103-token prompt splits1632+1632+839 under2048 batch limit. Generated-token head uniquely API-identified at final third call, row0. No performance/quality claim.')
out=d/'qwen_native_layer_closed_audit_v1.json';out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ('projection_count','different_projection_count','first_observed_different_projection_row','all_static_named_buffers_identical','activation_comparison_qualified','tensor_differences')}))
