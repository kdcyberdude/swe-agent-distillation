import collections,hashlib,json,pathlib,sys
sys.path.insert(0,'/tmp');from audit_qwen_native_boundary_v3 import audit
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-native-gdn-all-20261016-v1';spec=root/'benchmarks/training_perf/research/inference_adk_qwen_native_gdn_all_20261016_v1.json'
result=audit(job,spec);phases={}
for phase in ('native_before','native_after'):
 run=pathlib.Path(json.loads((job/'worker'/phase/'campaign_location.json').read_text())['directory']);states=[]
 for path in (run/'native_snapshot/workers').glob('gpu-*/report.json'):
  worker=json.loads(path.read_text());records=worker['native_FP8_full_fingerprints'];counts=collections.Counter(r['name'] for r in records)
  expected=[40,44,44,44,44,40][worker['rank']];assert len(counts)==expected and set(counts.values())=={3} and len(records)==3*expected
  for i,record in enumerate(records):
   call=i//expected;assert record['order']==i and record['tensors']['a']['shape'][0]==[1632,1632,839][call]
   assert set(record['tensors'])=={'a','a_scale','output'}
   assert {v['dtype'] for v in record['tensors'].values()}=={'torch.float8_e4m3fn','torch.float32','torch.bfloat16'}
   assert all(len(v['sha256'])==64 and int(v['sha256'],16)>=0 for v in record['tensors'].values())
   states.append(dict(record,rank=worker['rank'],uuid=worker['uuid'],call=call))
 phases[phase]=sorted(states,key=lambda r:(r['call'],r['rank'],r['order']))
changes=[];all_rows=[]
for a,b in zip(phases['native_before'],phases['native_after'],strict=True):
 for name in ('name','rank','uuid','call','order'):assert a[name]==b[name]
 assert {k:v['shape'] for k,v in a['tensors'].items()}=={k:v['shape'] for k,v in b['tensors'].items()}
 diff=[k for k in a['tensors'] if a['tensors'][k]['sha256']!=b['tensors'][k]['sha256']]
 row={k:a[k] for k in ('name','rank','uuid','call','order')};row['different_tensors']=diff;row['rows']=a['tensors']['a']['shape'][0];all_rows.append(row)
 if diff:changes.append(row)
assert len(all_rows)==768
result.update(full_target_projection_calls=768,changed_full_projection_calls=len(changes),first_changed_full_projection=changes[0] if changes else None,
 per_chunk=[dict(call=i,changed_calls=sum(r['call']==i for r in changes),first_change=next((r for r in changes if r['call']==i),None)) for i in range(3)],
 projection_call_comparison=all_rows,
 scope='Worker-generated full-tensor SHA records cover all256targetFP8projections across3realprefillchunks, original represented quantizedinput/F32scales/nativeBF16output. Original full tensors are not retained by this hash-only probe, so CPU verifies report/source/shape/order contracts rather than independently rehashing unavailable full arrays. Worker SHA helper tested against all CPU rows. Captured APIexact/uniqueheadidentity and920parameters audited separately. Stream synchronization precludes speed claims. First changed projection is a boundary; raw unquantized inputs/non-FP8modules are not captured. No root cause/fullquality/Mirage gain claimed.')
out=d/'qwen_native_gdn_all_fingerprints_closed_audit_v1.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['activation_comparison_qualified','full_target_projection_calls','changed_full_projection_calls','first_changed_full_projection','per_chunk','tensor_differences']},indent=2))
