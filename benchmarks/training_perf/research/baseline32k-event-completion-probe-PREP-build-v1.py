"""Held metadata from earned cases; no payload/model/hardware reads."""
import copy
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-event-completion-probe-'
spec = importlib.util.spec_from_file_location('completion_build_worker',HERE/(PREFIX+'worker-v1.py'))
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
SOURCE_NAMES = ('operation','worker','controller','root','PREP-build','CPUproof')


def build(*,include_proof=True):
    original = HERE/'baseline32k-large-attention-fused-op-numerical-PREP-v2.json'
    earned = HERE/'baseline32k-large-attention-fused-op-numerical-readout-v2.json'
    tuning = HERE/'baseline32k-large-attention-fused-tuning-actual-readout-v1.json'
    worker.require(worker.sha(earned)=='f91cd972c34ba71654c20fbd088438cbc91f6eff34d78b3c7f482ff9d43eaac1'
        and worker.sha(tuning)=='dd2f36e200eb09089de182948595d0aec4f2418e722c5296bee87df847e531fc','Immutable earned contraction readouts')
    plan = copy.deepcopy(worker.read(original))
    worker.require(all(worker.sha(p)==d for p,d in plan['source_sha256'].items()),'Original source closure unchanged')
    files = [HERE/(PREFIX+n+'-v1.py') for n in SOURCE_NAMES]
    files += [original,earned,tuning,HERE/'baseline32k-event-completion-observer-v1.py',
        HERE/'baseline32k-event-completion-CPUproof-v1.py',HERE/'baseline32k-event-completion-CPUproof-v1.json',
        HERE/'baseline32k-SFT600-event-envelope-design-v1.json',
        HERE/'baseline32k-large-attention-fused-op-numerical-root-v2.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-root-v1.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-controller-v2.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-worker-v2.py']
    site = worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch'
    files += [site/'cuda/streams.py',site/'include/c10/cuda/CUDAEvent.h']
    plan['source_sha256'].update({str(p):worker.sha(p) for p in files})
    if include_proof:
        proof = HERE/(PREFIX+'CPUproof-v1.json')
        plan['source_proof'][str(proof)] = worker.sha(proof)
        plan['source_sha256'][str(proof)] = worker.sha(proof)
    plan.update(schema='baseline32k_event_completion_probe_PREP_v1',default_off=True,dispatch_allowed=False,
        job_label='baseline32k-event-completion-loaded-operation-probe-v1',execution=worker.EXECUTION,
        cost=worker.operation.LIMITS,timeout_seconds=45,operation_callable=PREFIX+'operation-v1.py:run',
        observer_policy=worker.operation.OBSERVER_POLICY,benchmark_families=list(worker.operation.FAMILIES),
        acceptance='Predetermined10ms widths/initial query latency/gaps; at least one NOT_READY end witness per family; median host/CUDA overhead<=10%, maximum pair<=25%; any missing/error/overflow/reversal/unstopped =>unknown/reject.',
        benchmark='Three alternating control/observer pairs per native/fused family and both original cases; same fresh original timed Event handles and two original fences. Thread startup/drain separately retained.',
        arithmetic='Unchanged original native_serial and fused64x64/8; no numerical reference rerun or kernel qualification.',
        next_scope='Operation-only host completion/overhead probe. No training/full600/milestone qualification or revised kernel timings.',
        operand_payloads_reread_in_this_preparation=False)
    worker.validate_plan(plan,dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True)))
    return plan


if __name__=='__main__':
    worker.write(worker.PREP,build())
    print(json.dumps(dict(path=str(worker.PREP),sha256=worker.sha(worker.PREP),GPU_calls=0,fixture_payload_reads=0)))
