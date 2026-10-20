"""CPU-only exact diagnostic-word and endpoint comparison, without model reruns."""
import hashlib,json,math,time
from pathlib import Path
import torch
from safetensors import safe_open
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
def compare(left,right):
    values=[]
    with safe_open(str(left),framework='pt',device='cpu') as first,safe_open(str(right),framework='pt',device='cpu') as second:
        assert set(first.keys())==set(second.keys())
        for key in first.keys():
            a,b=first.get_tensor(key),second.get_tensor(key)
            assert a.shape==b.shape and a.dtype==b.dtype
            assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
            values.append(dict(key=key,shape=list(a.shape),dtype=str(a.dtype),bytes_equal=torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8))))
    return dict(left=ref(left),right=ref(right),tensors=values,all_tensor_words_equal=all(row['bytes_equal'] for row in values))
began=time.monotonic()
control=Q/'large-sft50-GPU24-VJP-model-20261019-v1';candidate=Q/'large-sft50-async-diagnostics-model-20261020-v1'
for directory in (control,candidate):
    receipt=read(directory/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed'
proof=read(A/'async_model_readout_v1.json');assert proof['passed'] and proof['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
gradients=[dict(rank=rank,repetition=rep,**compare(control/'worker'/f'rank{rank}.rep{rep}.owned_document_gradients.safetensors',
    candidate/'worker'/f'rank{rank}.rep{rep}.owned_document_gradients.safetensors')) for rank in range(6) for rep in range(3)]
endpoint=compare(control/'worker/rank0.training-state.safetensors',candidate/'worker/rank0.training-state.safetensors')
assert len(endpoint['tensors'])==880
diagnostics=[]
for rank in range(6):
    old=read(control/'worker'/f'rank{rank}.result.json');new=read(candidate/'worker'/f'rank{rank}.result.json')
    assert len(old['rows'])==len(new['rows'])==3
    closure=new['async_diagnostics_closure_monotonic_ns']/1e9
    stop=new['rows'][-1]['stop_monotonic_seconds'];assert math.isfinite(closure) and closure>=stop
    diagnostics.append(dict(rank=rank,all_update_adapter_SHA_equal=old['optimizer_update_evidence']==new['optimizer_update_evidence'],
        closure_seconds_after_last_measured_stop=closure-stop,requested_pinned_bytes=new['async_diagnostics']['requested_pinned_bytes']))
quality=read(A/'GPU24_quality_readout_v1.json');assert quality['short_heldout_endpoint_passed']
report=dict(schema='large_sft_async_exact_control_pair_v1',readout=ref(A/'async_model_readout_v1.json'),
    all18_owned_gradient_tensor_words_equal=all(row['all_tensor_words_equal'] for row in gradients),owned_gradient_diagnostics=gradients,
    all880_endpoint_tensor_words_equal=endpoint['all_tensor_words_equal'],endpoint=endpoint,diagnostics=diagnostics,
    previous_exact_endpoint_short_quality=ref(A/'GPU24_quality_readout_v1.json'),
    previous_short_quality_reusable_by_exact_endpoint=endpoint['all_tensor_words_equal'],
    actual_six_rank_requested_pinned_bytes=sum(row['requested_pinned_bytes'] for row in diagnostics),
    CPU_seconds=time.monotonic()-began,source=ref(__file__),native_byte_differences_are_diagnostic_only=True,
    final_deferred_diagnostics_are_outside_last_step_clock=True,whole_job_cost_requires_including_diagnostic_closure=True,
    sustained600_qualified=False,longer_multiple_seed_quality_qualified=False,MFU_qualified=False,scope=__doc__)
path=A/'async_model_exact_control_pair_v1.json'
with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(report=ref(path),all18_gradient_words_equal=report['all18_owned_gradient_tensor_words_equal'],all880_state_words_equal=report['all880_endpoint_tensor_words_equal'],CPU_seconds=report['CPU_seconds'])))
