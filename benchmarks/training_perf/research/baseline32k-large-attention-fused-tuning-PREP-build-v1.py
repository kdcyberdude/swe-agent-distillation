"""Compact launch-only plan from existing earned fixture/source metadata."""
import copy
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-fused-tuning-'
spec = importlib.util.spec_from_file_location('held_tuning_worker', HERE/(PREFIX+'worker-v1.py'))
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
SOURCE_NAMES = ('operation', 'worker', 'controller', 'root', 'PREP-build', 'CPUproof')


def build(*, include_proof=True):
    old_prep = HERE/'baseline32k-large-attention-fused-op-numerical-PREP-v2.json'
    earned = HERE/'baseline32k-large-attention-fused-op-numerical-readout-v2.json'
    worker.require(worker.sha(earned) == 'f91cd972c34ba71654c20fbd088438cbc91f6eff34d78b3c7f482ff9d43eaac1', 'Pinned earned actual numeric2/resource readout')
    plan = copy.deepcopy(worker.read(old_prep))
    worker.require(all(worker.sha(p) == h for p, h in plan['source_sha256'].items()), 'All existing fixture/source history unchanged')
    files = [HERE/(PREFIX+n+'-v1.py') for n in SOURCE_NAMES]
    files += [old_prep, earned, HERE/'baseline32k-large-attention-fused-op-compiled-resources-v1.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-root-v2.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-root-v1.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-controller-v2.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-worker-v2.py']
    for suffix in ('runtime/jit.py', 'compiler/compiler.py', 'backends/nvidia/driver.c'):
        files.append(worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/triton'/suffix)
    plan['source_sha256'].update({str(p): worker.sha(p) for p in files})
    if include_proof:
        proof = HERE/(PREFIX+'CPUproof-v1.json')
        plan['source_proof'][str(proof)] = worker.sha(proof)
        plan['source_sha256'][str(proof)] = worker.sha(proof)
    plan.update(schema='baseline32k_fused_launch_tuning_PREP_v1', default_off=True, dispatch_allowed=False,
        job_label='baseline32k-large-attention-fused-launch-tuning-AD102-v1', execution=worker.EXECUTION,
        cost=worker.operation.LIMITS, timeout_seconds=90,
        operation_callable=PREFIX+'operation-v1.py:run',
        launch_geometries=[list(x) for x in worker.operation.GEOMETRIES],
        unchanged_kernel_source_sha256=worker.operation.KERNEL_SHA,
        previous_actual_numerical_resource_readout=dict(path=str(earned), sha256=worker.sha(earned)),
        launch_hypothesis='Smaller M/N accumulators and four warps may reduce REG255/local storage; actual resource/throughput outcome unknown.',
        reference_reuse='Original oracle/policy/source and numeric2 result pinned. No reference tensor payload retained; compute one original FP32 reference/envelope per case and share across all launches.',
        benchmark='Three alternating-order pairs per variant versus original fused64x64/8 control, JIT/error/resource phases excluded; stop when both host/CUDA are>1.25x control.',
        split_KV_CTA_hypothesis='Independent K/V CTAs could reduce live accumulators but add operand traffic/launches; defer until launch-only screen.',
        operand_payloads_reread_in_this_preparation=False,
        next_scope='Launch-only resource/numerical/timing screen; no whole-VJP/nativeSFT/600 or quality qualification.')
    admitted = dict(plan, default_off=False, dispatch_allowed=True,
        root_admission=dict(review={}, attempt_id='0'*32, admitted=True))
    worker.validate_plan(plan, admitted)
    return plan


if __name__ == '__main__':
    worker.write(worker.PREP, build())
    print(json.dumps(dict(path=str(worker.PREP), sha256=worker.sha(worker.PREP), fixture_payload_reads=0, GPU_calls=0)))
