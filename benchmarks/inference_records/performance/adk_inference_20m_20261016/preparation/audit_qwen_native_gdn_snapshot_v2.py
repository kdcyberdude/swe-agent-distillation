import hashlib,json,pathlib,sys
import torch
sys.path.insert(0,'/tmp');from audit_qwen_native_boundary_v3 import audit
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-native-gdn-snapshot-20261016-v2';spec=root/'benchmarks/training_perf/research/inference_adk_qwen_native_gdn_snapshot_20261016_v2.json'
result=audit(job,spec);phases={};sources={};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def raw(value):return torch.empty(value.numel(),dtype=value.dtype).copy_(value.reshape(-1)).view(torch.uint8).numpy().tobytes()
for phase in ('native_before','native_after'):
 run=pathlib.Path(json.loads((job/'worker'/phase/'campaign_location.json').read_text())['directory']);workers=list((run/'native_snapshot/workers').glob('gpu-*/report.json'))
 reports=[(p,json.loads(p.read_text())) for p in workers];selected=[(p,r) for p,r in reports if r['native_GDN36']];assert len(selected)==1
 path,worker=selected[0];assert worker['rank']==3 and worker['uuid']=='c919cc4d-df44-8633-7870-f4f1ac6b21e4' and len(worker['native_GDN36'])==3
 calls=[]
 for record in worker['native_GDN36']:
  p=path.parent/record['file'];values=torch.load(p,weights_only=True,map_location='cpu');assert set(values)==set(record['tensors'])
  for name,value in values.items():
   info=record['tensors'][name];assert list(value.shape)==info['shape'] and str(value.dtype)==info['dtype'] and hashlib.sha256(raw(value)).hexdigest()==info['sha256']
   assert torch.isfinite(value.float()).all()
  assert values['mixed_qkvz'].shape[0]==[1632,1632,839][record['call']]
  sources[str(p)]=sha(p);calls.append(values)
 phases[phase]=calls
comparisons=[]
for i,(before,after) in enumerate(zip(phases['native_before'],phases['native_after'],strict=True)):
 assert before.keys()==after.keys();rows={}
 for name,a in before.items():
  b=after[name];assert a.shape==b.shape and a.dtype==b.dtype;delta=a.double()-b.double()
  rows[name]=dict(shape=list(a.shape),different=int((a!=b).sum()),relative_l2=(delta.norm()/a.double().norm().clamp_min(1e-30)).item(),max_abs=delta.abs().max().item())
 comparisons.append(dict(call=i,rows=before['mixed_qkvz'].shape[0],full_native_inputs_identical=all(rows[n]['different']==0 for n in ('mixed_qkvz','ba','mixed_qkv','b','a')),
  initial_state_mask_before=before['metadata_prefill_has_initial_state'].tolist(),initial_state_mask_after=after['metadata_prefill_has_initial_state'].tolist(),tensors=rows))
result.update(GDN36_tensor_files_sha256=sources,GDN36_full_call_comparisons=comparisons,
 scope='Two fresh native engines, unique API-identified final head and passive copying gate pass. Full GDN36 original inputs/metadata/selectedstates and outputs across all three actualprefillchunks. Before-state bytes under false initial-state mask are not causal evidence; physical cache indices are metadata, not common-state equality. No arithmetic change, full quality or speed gain claimed.')
out=d/'qwen_native_gdn_closed_audit_v2.json';out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(earliest_observed_boundary=result['earliest_observed_boundary'],tensor_differences=result['tensor_differences'],calls=[dict(call=c['call'],rows=c['rows'],full_native_inputs_identical=c['full_native_inputs_identical'],initial_state_mask=c['initial_state_mask_before'],different_tensors={k:v for k,v in c['tensors'].items() if v['different']}) for c in comparisons]),indent=2))
