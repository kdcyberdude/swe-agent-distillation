import collections,hashlib,json,pathlib,runpy
import torch
state=runpy.run_path('/tmp/audit_qwen_native_gdn_all_v1.py');result=state['result'];job=state['job'];d=state['d'];records={};tensor_sources={}
for phase in ('native_before','native_after'):
 run=pathlib.Path(json.loads((job/'worker'/phase/'campaign_location.json').read_text())['directory']);selected={}
 for path in (run/'native_snapshot/workers').glob('gpu-*/report.json'):
  worker=json.loads(path.read_text());rows=worker['native_GDN_full'];counts=collections.Counter(r['name'] for r in rows)
  assert len(counts)==[8,8,8,9,8,7][worker['rank']] and set(counts.values())=={3}
  for row in rows:
   p=path.parent/row['file'];values=torch.load(p,weights_only=True,map_location='cpu');assert set(values)==set(row['tensors'])
   mask=values['metadata_prefill_has_initial_state'].tolist()
   for name,value in values.items():
    info=row['tensors'][name];assert list(value.shape)==info['shape'] and str(value.dtype)==info['dtype']
    raw=torch.empty(value.numel(),dtype=value.dtype,device='cpu').copy_(value.reshape(-1)).view(torch.uint8).numpy().tobytes()
    assert hashlib.sha256(raw).hexdigest()==info['sha256']
    if not(name.startswith('before_') and not any(mask)):assert torch.isfinite(value.float()).all()
   assert values['mixed_qkvz'].shape[0]==[1632,1632,839][row['call']]
   key=(row['call'],int(row['name'].split('.')[3]));assert key not in selected
   selected[key]=dict(row,path=str(p),rank=worker['rank'],initial_state_mask=mask)
   tensor_sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
 assert len(selected)==144;records[phase]=selected
comparisons=[]
for key,a in sorted(records['native_before'].items()):
 b=records['native_after'][key];assert a['rank']==b['rank'] and a['name']==b['name'] and a['initial_state_mask']==b['initial_state_mask']
 assert {k:v['shape'] for k,v in a['tensors'].items()}=={k:v['shape'] for k,v in b['tensors'].items()}
 different=[k for k in a['tensors'] if a['tensors'][k]['sha256']!=b['tensors'][k]['sha256']]
 used_state=[k for k in ('before_conv','before_ssm') if any(a['initial_state_mask'])]
 preconditions=('mixed_qkvz','ba',*used_state,'metadata_has_initial_state','metadata_non_spec_query_start_loc','metadata_prefill_has_initial_state','metadata_prefill_query_start_loc','metadata_chunk_indices','metadata_chunk_offsets')
 comparisons.append(dict(call=key[0],layer=key[1],rank=a['rank'],name=a['name'],different_tensors=different,initial_state_mask=a['initial_state_mask'],full_inputs_and_used_state_identical=not any(k in different for k in preconditions),native_before_tensor=a['path'],native_after_tensor=b['path']))
changed=[r for r in comparisons if any(k in r['different_tensors'] for k in ('mixed_qkvz','ba','core_output','packed_output','after_conv','after_ssm'))];first=changed[0] if changed else None
if first:
 a=torch.load(first['native_before_tensor'],weights_only=True,map_location='cpu');b=torch.load(first['native_after_tensor'],weights_only=True,map_location='cpu');differences={}
 for name in ('mixed_qkvz','ba','before_conv','before_ssm','after_conv','after_ssm','core_output','packed_output'):
  delta=a[name].double()-b[name].double();differences[name]=dict(different=int((a[name]!=b[name]).sum()),relative_l2=(delta.norm()/a[name].double().norm().clamp_min(1e-30)).item(),max_abs=delta.abs().max().item())
 first=dict(first,tensor_differences=differences)
result.update(full_GDN_prefill_calls=144,full_GDN_tensor_file_count=len(tensor_sources),full_GDN_tensor_files_sha256=tensor_sources,first_changed_full_GDN_call=first,full_GDN_call_comparisons=comparisons,
 full_GDN_scope='All48target GDNblocks across3realprefillchunks, bothfreshengines, all288savedtensorfiles independently CPU-rehashed/shape/finiteness checked for inputs/outputs/usedstates. Before-state under false initial-state mask is unused and not causal. Metadata cache indices can differ without value differences. Original projectedpackedinputs/metadata/selectedconvSSMbefore-after/coreoutput-before-gatednorm/packedoutputafter; raw hidden before projections not captured. Native math unchanged; first common-input/core-output difference localizes a native operation boundary, not yet a specific compiler/kernel root cause. No speed/quality promotion.')
out=d/'qwen_native_gdn_all_closed_audit_v1.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(full_GDN_prefill_calls=144,full_GDN_tensor_file_count=len(tensor_sources),first_changed_full_GDN_call=first),indent=2))
