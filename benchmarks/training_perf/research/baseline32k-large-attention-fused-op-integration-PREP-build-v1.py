"""Reuse actual historical QKV/incoming and FP32 files; no payload/hash reread."""
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
spec=importlib.util.spec_from_file_location('held_integration_worker',HERE/(PREFIX+'integration-worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def compact(path):
    worker.require(Path(path).stat().st_size<=2**20,'Only compact earned metadata/source')
    return worker.read(path)


def build(include_proof=True):
    baseline=compact(HERE/(PREFIX+'numerical-PREP-v1.json'))
    original=HERE/'sft31-current-attention8-qualified-fixture-resume-20261009-operation-admitted-plan-v3.json'
    original_plan=compact(original);join=original_plan['capture_join']
    metadata_path=Path(join['metadata']['global']['path']);meta=compact(metadata_path)
    worker.require(worker.sha(metadata_path)==join['metadata']['global']['sha256']
        and compact(join['outer_receipt']['path'])['exit_code']==0
        and worker.sha(join['outer_receipt']['path'])==join['outer_receipt']['sha256']
        and worker.sha(join['root_capture_review']['path'])==join['root_capture_review']['sha256'],
        'Actual old full-input capture/provenance; no synthetic or changed input join')
    old_job=worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_native_attention_GPU_accum_FP32_operation_resume_20261009_v3'
    report_path=old_job/'worker/operation.json';report=compact(report_path)
    old_sources=compact(old_job/'job.json')['source_sha256']
    original_source=HERE/'sft31-current-attention8-qualified-fixture-resume-20261009-operation-v3.py'
    source_pin=next(s for s in original_plan['sources'] if s['path']==str(original_source))
    worker.require(old_sources[str(original)]==worker.sha(original)
        and old_sources[str(original_source)]==source_pin['sha256']==worker.sha(original_source),
        'Actual old queued source/admission joined to immutable same-input FP32 producer')
    reference=next(c for c in report['cases'] if c['kind']=='global')['reference']
    worker.require(reference['path']==str(old_job/'worker/global-FP32-reference.safetensors')
        and report['numerical_qualified'] is False and report['status']=='FAILED_BEFORE_NUMERICAL_QUALIFICATION'
        and compact(old_job/'receipt.json')['finished_utc']
        and reference['sha256']=='67df7e9675b928929f61338e4308bcebbe2f348c438fdf461aa16f96ccbe997b',
        'Retain original failure and exact same-input FP32 reference, not old numerical qualification')
    row=dict(label='global1924',query_start=0,query_end=1924,metadata=meta,
        tensors=dict(payload=meta['payload'],reference=reference))
    payloads={v['path']:v['sha256'] for v in row['tensors'].values()}
    for item in row['tensors'].values():
        worker.require(Path(item['path']).stat().st_size==item['bytes'],'Existing earned file sizes; no payload read')
    sources={p:d for p,d in baseline['source_sha256'].items() if p not in baseline['fixture_payload_sha256']}
    references=[original,metadata_path,Path(join['outer_receipt']['path']),Path(join['root_capture_review']['path']),
        report_path,old_job/'receipt.json',old_job/'job.json',old_job/'launch.json',original_source]
    references += [HERE/(PREFIX+n) for n in ('integration-v1.py','integration-worker-v1.py',
        'integration-controller-v1.py','integration-PREP-build-v1.py','integration-CPUproof-v1.py')]
    for path in references:sources[str(path)]=worker.sha(path)
    plan=dict(schema='baseline32k_current_attention_historical1924_integration_PREP_v1',default_off=True,
        dispatch_allowed=False,job_label='baseline32k-large-attention-fused-op-integration1924-AD102-v1',
        cohort='historical1924_global_numerical_only',reserved_gpus=list(range(6)),
        active_compute_physical_gpu=2,physical6_excluded=True,GPU_UUIDs=baseline['GPU_UUIDs'],
        execution=worker.EXECUTION,timeout_seconds=120,policy=worker.operation.POLICY,cost=worker.operation.LIMITS,
        fixture_manifest=dict(path=str(metadata_path),sha256=worker.sha(metadata_path)),fixture_metadata=meta,
        fixture_records=[row],retained_FP32_reference=reference,fixture_payload_sha256=payloads,
        fixture_stable_stat={p:worker.stable_stat(Path(p)) for p in payloads},
        payload_bytes=sum(v['bytes'] for v in row['tensors'].values()),source_sha256=sources,
        original_capture_provenance=join,old_FP32_reference_failure=dict(path=str(report_path),sha256=worker.sha(report_path)),
        reference_reuse=dict(identical_represented_inputs={n:meta['tensors'][n]['represented_sha256'] for n in ('Q','K','V','gO')},
            identical_shape=[1,32,1924,512],causal=True,window=None,query_scale=1.0,dropout=0.0,
            math='FP32 ideal causal softmax QK, Y=PV, dS=P*(dP-sum(P*dP)),dQ,dK,dV; reversed head accumulation. Current256-query partition does not change mathematical expression; FP32 oracle certainty stays unknown.',
            source_flags='Original reference execution TF32/reduced reductions disabled',FP32_oracle_error_certified=False),
        estimated_GPU_memory_bound_bytes=2*2**30,
        qualification=dict(numerical=False,pilot=False,broader=False,training_speedup=None,useful_MFU=None,
            current32K_performance=False),payload_reads_in_this_preparation=0,
        decision='Verify actual native/fused wholeFW/gQ/gK/gV integration against retained same-input FP32, preserve strict zero/cancellation/outlier gates and first local failure. No training recapture or32K performance claim.')
    if include_proof:
        proof_path=HERE/(PREFIX+'integration-CPUproof-v1.json');proof=compact(proof_path)
        worker.require(proof['passed'] and proof['GPU_calls']==proof['framework_imports']==0
            and all(worker.sha(p)==d for p,d in proof['source_sha256'].items()),'Actual default-off source/interface proof')
        plan['source_proof']={str(proof_path):worker.sha(proof_path)}
    return plan


if __name__=='__main__':print('{"default_off":true,"GPU_calls":0,"fixture_payload_reads":0}')
