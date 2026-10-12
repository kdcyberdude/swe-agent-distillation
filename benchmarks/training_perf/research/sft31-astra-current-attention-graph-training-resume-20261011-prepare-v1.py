"""CPU-only bounded source/compact metadata preparation; never imports Torch."""
import ast, hashlib, json
from pathlib import Path
H=Path(__file__).resolve().parent
P='sft31-astra-current-attention-graph-training-resume-20261011-'
inputs={}
def read(name):
 p=H/name; b=p.read_bytes(); assert len(b)<2**20
 inputs[str(p)]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
 return json.loads(b)
policy=read('sft31-current-hardware-aware-placement-resume-20261010-policy-v1.json')
runtime=read('sft31-placement-replay-sustained-reader-resume-20261011-runtime-closure-v2.json')
rows=[]; ranks=[]
for rank in range(6):
 lengths=[]
 for batch,b in enumerate(policy['batches']):
  ix=b['order_by_rank'][rank]; e=b['examples'][ix]; t=e['input_tokens']; lengths.append(t)
  for kind,h,d,w in [('local',16,256,1024),('global',4,512,None)]:
   q=[1,32,t,d]; kv=[1,h,t,d]; go=[1,t,32,d]
   rows.append(dict(rank=rank,batch_index=batch,original_example_index=ix,instance_id=e['instance_id'],T=t,kind=kind,window=w,
    Q=q,K=kv,V=kv,gO=go,Q_stride=[32*t*d,d,32*d,1],K_stride=[h*t*d,d,h*d,1],V_stride=[h*t*d,d,h*d,1],gO_stride=[t*32*d,32*d,d,1],
    dtype='torch.bfloat16',device=f'cuda:{rank} (rank-visible device index must be checked)',
    key_phases=['forward','vjp'],stride_status='source-derived expected dense pre-transpose QKV; gO contiguous expectation; runtime exact stride witness REQUIRED'))
 n=len(set(lengths)); m=runtime['per_rank'][rank]; cap=policy['GPUs'][rank]['unchanged_training_memory_cap_MiB']*2**20
 # F static QKV + output Q, VJP static QKV+gO + output QKV, per distinct T and kind.
 resident=319488*sum(set(lengths))
 ranks.append(dict(rank=rank,lengths=lengths,distinct_lengths=n,required_graph_keys=4*n,static_inputs_and_graph_outputs_BF16_bytes_lower_bound=resident,
  max_per_call_public_QKV_clone_bytes=40960*max(lengths),graph_private_scratch_and_allocator_overhead_bytes=None,
  unchanged_cap_bytes=cap,observed_allocated_peak_bytes=m['peak_allocated_bytes'],observed_reserved_peak_bytes=m['peak_reserved_bytes'],
  cap_minus_observed_reserved_minus_resident_lower_bound_bytes=cap-m['peak_reserved_bytes']-resident,
  fit_qualified=False))
for name in ['sft31-astra-current-attention-graph-resume-20261011-candidate-v1.py',P+'candidate-v1.py']:
 b=(H/name).read_bytes(); ast.parse(b);inputs[str(H/name)]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
assert len(rows)==72 and sum(x['required_graph_keys'] for x in ranks)==sum(4*len(set(x['lengths'])) for x in ranks)
result=dict(schema='held_attention_training_graph_inventory_v1',default_off=True,dispatch_allowed=False,GPU_calls=0,framework_imports=[],tensor_payload_bytes=0,
 source_metadata_bytes_read=sum(v['bytes'] for v in inputs.values()),resources=dict(CPU=44,threads=1,RAM_MiB=512,wall_seconds_per_stage=180,read_cap_MiB=32),
 refs=inputs,shape_inventory=rows,rank_budgets=ranks,
 exact_runtime_stride_inventory_available=False,
 first_blocking_dependency='Operation correctness/capture success required; then exact runtime layout witnesses and communicator-quiescent explicit preparation boundary are absent. Current Schedule permits only 2 keys and total allocator <=4GiB, so cannot bind complete current training.',
 resident_budget_contract='Resident estimate is a lower bound, not a cap. Reserve public clones and measured graph-private scratch on top; current peaks include placement/cache but are historical. Unknown scratch means no conservative fit proof is possible. Do not consume apparent headroom without live fit measurement.',
 first_seen_policy='Reject unknown keys. No automatic capture, eviction, hidden prewarm, duplicated optimizer/training step, or objective mutation.',
 timing='Explicit shape preparation belongs to whole-job wall/energy; any preparation during productive interval remains inside that interval. Original warm/reset schedule is not permission to warm future optimizer updates.',
 next_minimal_step='After successful operation readout, bounded standalone capture/stride/pool probe for missing global and largest representative key. Then design an explicit all-rank quiescent capture boundary with no active P2P/collectives or allocator activity; include drain/capture/warmup costs. Only then original-six matched integration, followed by separately admitted sustained600 if fit/correctness pass.',
 source_checks=dict(AST=True,all_6_batches_all_6_ranks_local_global=True,analytic_resident_formula=True))
(H/(P+'preparation-v1.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'written':P+'preparation-v1.json','rank_budgets':ranks}))
