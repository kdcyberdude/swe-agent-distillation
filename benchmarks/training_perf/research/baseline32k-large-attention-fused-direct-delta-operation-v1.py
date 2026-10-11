"""One candidate VJP against earned native BF16 outputs; no oracle or control rerun."""
import importlib.util
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_direct_delta_original',HERE/'baseline32k-large-attention-fused-op-integration-v1.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
numeric=original.numeric
POLICY=dict(original.POLICY,scope='Direct candidate-to-earned-native gradient diagnostic only; native is not an independently certified ideal oracle')
LIMITS=dict(original.LIMITS,root_queue_timeout_seconds=45,worker_timeout_seconds=30,timed_repeats=0)
CONTRACT=dict(candidate_VJP_calls=1,native_VJP_calls=0,forward_calls=0,FP32_reference_calls=0,
    baseline='Earned native BF16 gK/gV plus first8 retained gQ witness rows',
    arithmetic='Frozen current fused64x64w8/BK32 kernel and complete original pointwise/mask/queryscale contract',
    decision='Measure direct fusion-only gK/gV deltas while retaining shared native failures; no whole attention qualification')


def run(torch,q,k,v,incoming,*,fixture_receipt,native_baseline,enabled=False):
    if not enabled:raise RuntimeError('Root admission and real retained inputs required')
    original.fixture_gate(fixture_receipt,q.shape[2])
    implementation=original.backend(torch,True)
    implementation.validate(q,k,v,incoming,window=None)
    if implementation.flags()!=[True,False,False,False,False]:raise ValueError('Original strict arithmetic region')
    if sum(x.numel()*x.element_size() for x in (q,k,v,incoming))>LIMITS['fixture_CUDA_bytes_max']:
        raise ValueError('Original represented input capacity')
    torch.cuda.reset_peak_memory_stats(q.device)
    torch.cuda.synchronize(q.device)
    start=time.perf_counter()
    gradients=implementation.vjp(q,k,v,incoming,None)
    torch.cuda.synchronize(q.device)
    seconds=time.perf_counter()-start
    if seconds>=LIMITS['worker_timeout_seconds'] or torch.cuda.max_memory_reserved(q.device)>LIMITS['GPU_peak_reserved_bytes']:
        raise ValueError('Bounded candidate-only operation cost')
    comparisons={}
    for name,value in zip(('gK','gV'),gradients[1:]):
        reference=native_baseline[name]
        comparisons[name]=dict(candidate_to_earned_native=original.errors(torch,value,reference),
            native_candidate_exact=bool(torch.equal(value,reference)),
            reference_scope='Captured original native BF16 output; not FP32 ideal or training-quality evidence')
    samples=[]
    for row in native_baseline['gQ_samples']:
        value=gradients[0][0,row['head'],row['position']].float()
        baseline=row['value'].float()
        difference=value-baseline
        samples.append(dict(head=row['head'],position=row['position'],
            exact=bool(torch.equal(value,baseline)),finite=bool(torch.isfinite(value).all().item()),
            maximum_absolute_delta=float(difference.abs().max().item()),
            relative_L2=float(difference.norm().item())/max(float(baseline.norm().item()),torch.finfo(torch.float32).tiny)))
    return dict(schema='baseline32k_fused_candidate_native_direct_delta_v1',status='candidate_native_delta_complete',
        contract=CONTRACT,fixture_receipt=fixture_receipt,policy=POLICY,limits=LIMITS,
        native_baseline_witness=native_baseline['witness'],comparisons=comparisons,gQ_witness_rows=samples,
        candidate_native_delta_within_original_diagnostic_bounds=all(
            r['candidate_to_earned_native']['diagnostic_screen_pass'] for r in comparisons.values()),
        candidate_ledger=dict(implementation.ledger),kv_fusion_ledger=dict(implementation.kv_fusion_ledger),
        diagnostic_candidate_JIT_and_VJP_host_seconds=seconds,steadystate_VJP_seconds=None,VJP_speedup=None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(q.device),FP32_reference_recomputed=False,
        native_VJP_recomputed=False,numerical_qualified=False,pilot_quality_qualified=False,
        broader_quality_qualified=False,training_speedup=None,useful_MFU=None,
        scope='Historical1924 direct gradient delta only. Shared native failures remain retained; execution success is not numerical qualification. No whole-model/32K/600s claim.')


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"fixture_payload_reads":0}')
