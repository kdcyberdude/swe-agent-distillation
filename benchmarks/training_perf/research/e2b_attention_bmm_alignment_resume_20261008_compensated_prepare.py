"""Bounded stdlib preparation of the held compensated BF16 operation."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated as worker


def prepare():
    began = time.monotonic()
    original, here, root = worker.original, worker.HERE, worker.ROOT
    original.require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU46 and empty CUDA')
    original.require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
                     'One math thread')
    audit_path = here / 'e2b-attention-bmm-alignment-resume-20261008-fp32-readout-result-v1.json'
    audit = original.read(audit_path)
    original.require(audit['status'] == 'ACTUAL_FP32_ARMS_STOPPED_CLEARLY_SLOWER'
                     and audit['actual_receipt_and_declared_archives_pass'] is True
                     and audit['actual_owned_import_closure_complete'] is True
                     and audit['GPU_receipt']['exit_code'] == 0, 'Earned actual preceding operation evidence')
    prep = original.read(worker.previous.PREP)
    pins = dict(prep['source_sha256'])
    paths = [Path(worker.__file__), Path(__file__).resolve(), audit_path,
             here / 'e2b_attention_bmm_alignment_resume_20261008_fp32_readout.py',
             here / 'e2b-attention-bmm-alignment-resume-20261008-fp32-readout-CPU-receipt-v1.json',
             root / 'benchmarks/.venv/lib/python3.12/site-packages/triton/language/core.py',
             root / 'benchmarks/.venv/lib/python3.12/site-packages/triton/runtime/jit.py']
    for path in paths:
        pins[str(path)] = original.sha(path)
    prep.update(schema='e2b_attention_bmm_compensated_preparation_v1',
        worker=str(Path(worker.__file__)), worker_sha256=original.sha(worker.__file__),
        decision='Can direct represented BF16 Triton dot chunks32/128 with FP32 Kahan combination avoid the measured FP32 cast/split slowdown and satisfy the unchanged full-array AV/dQ gates? Timing includes output allocation, masked tails and BF16 store. Native/captured controls remain failing controls. No SFT or quality promotion.',
        policy=json.loads(json.dumps(worker.POLICY)), source_sha256=pins,
        source_fork_sha256=hashlib.sha256(worker.source().encode()).hexdigest(),
        hold_reason='Root source/live-owner/resource admission required; unchanged actual head0 operands and strict budgets; Triton compilation/GPU semantics pending',
        previous_operation_diagnostic=dict(path=str(audit_path), sha256=original.sha(audit_path)),
        arithmetic_hypothesis='The measured native AV/dQ controls have133/278 coordinate outliers while every row/zero gate passes; selected prior outliers exhibit strong cancellation above direct BF16 rounding floor. Resetting FP32 dot accumulators each32/128 products and compensated FP32 chunk summation targets long-reduction accumulation error. Short-chunk tensor-core error remains to be measured; this is not a correctness claim.',
        performance_hypothesis='Actual ordinary FP32 casts+mm cost0.9901/0.9904ms versus BF16 native0.6897/0.6904ms. Direct BF16 loads avoid the whole-input FP32 materialization (about236MB of FP32 operands) and FP64 partial outputs. Earlier provisional padded-BF16 AV/dQ screens were about0.491ms including padding copies, indicating about0.20ms possible scheduling margin but no controlled or source-qualified speed claim. Kahan adds four FP32 elementwise operations per chunk in registers; two fixed chunk sizes test this tradeoff cheaply.',
        reference_reuse='Previous runs retained summarized references only, so fresh represented FP64 contractions are recomputed once per case and shared across controls and promising arms; immutable actual BF16 fixtures and original numerical contract are reused.',
        dispatch_dependency='Root must admit one G1/1CPU/16GiBhost slot before the controlled all-six SFT barrier. An idle G1 cannot run this while other admitted jobs consume all26CPU/208GiBhost.',
        expected_actual_owned_unique_files=13, input_casts=False, output_allocation_inside_timing=True,
        maximum_new_JIT_variants=2, GPU_validation_pending=True)
    prep.pop('CPU_admission_proof', None)
    prep.pop('CPU_source_proof', None)
    compile(Path(worker.__file__).read_text(), str(worker.__file__), 'exec')
    compile(worker.source(), str(worker.__file__) + ':generated', 'exec')
    for row in audit['owned_module_inventory'].values():
        original.require(pins.get(row['path']) == row['sha256'], 'Prior actual owned helper pin remains intact')
    inventory = worker.prior.guard_owned_modules(prep)
    original.require('torch' not in sys.modules and 'triton' not in sys.modules and 'numpy' not in sys.modules,
                     'Source-only preparation imports no GPU/math framework')
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False, dispatch_allowed=True, hold_reason=None,
                    root_source_admission=dict(path='/source-proof/root-review.json', sha256='0' * 64))
    admitted['source_sha256']['/source-proof/root-review.json'] = '0' * 64
    worker.previous.plan_contract(prep, admitted)
    bad = copy.deepcopy(admitted)
    bad['policy']['coordinate_BF16_ULP'] = 2.0
    try:
        worker.previous.plan_contract(prep, bad)
    except ValueError:
        pass
    else:
        raise ValueError('Original tolerance mutation was accepted')
    bad = copy.deepcopy(admitted)
    bad['capture_audit']['sha256'] = '0' * 64
    try:
        worker.previous.plan_contract(prep, bad)
    except ValueError:
        pass
    else:
        raise ValueError('Actual capture replacement was accepted')
    raw = worker.source()
    original.require(raw.index('owned_modules = guard_owned_modules(plan)') < raw.index('torch.cuda.set_per_process_memory_fraction')
                     and raw.count('compensated_mm(a, b,') == 2 and raw.count('reference = torch.mm(a.double(), b.double())') == 1,
                     'Complete owned source guard and shared fresh references precede candidate arithmetic')
    inert = subprocess.run([sys.executable, str(worker.__file__)], capture_output=True, text=True, timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr
                     and json.loads(inert.stdout) == dict(dispatch_allowed=False, framework_GPU_HTTP_calls=0), 'Inert default CLI')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * 1024
    original.require(hwm <= 200 * 2**20 and time.monotonic() - began <= 120, 'Bounded CPU source preparation')
    proof_path = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated-CPU-source-proof-v1.json'
    proof = dict(schema='e2b_attention_bmm_compensated_CPU_source_proof_v1', status='HELD_SOURCE_CONTRACT_PASS_GPU_PENDING',
        source_sha256=original.sha(worker.__file__), source_fork_sha256=prep['source_fork_sha256'],
        actual_owned_CPU_import_inventory=inventory, source_only=True, no_Torch_numpy_Triton_imports=True,
        default_CLI_inert=True, original_tolerance_mutation_rejected=True, actual_capture_replacement_rejected=True,
        owned_runtime_guard_before_arithmetic=True, compensation_configuration=worker.CONFIG,
        CPU_affinity=[46], math_threads=1, CUDA_VISIBLE_DEVICES='', AS_cap_bytes=2**30,
        peak_RSS_bytes=hwm, wall_seconds=time.monotonic() - began, GPU_validation_pending=True)
    original.write(proof_path, proof)
    prep['CPU_source_proof'] = dict(path=str(proof_path), sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP, prep)
    plan_path = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated-admitted-plan-v1.json'
    manifest = original.read(here / 'e2b-attention-bmm-alignment-resume-20261008-fp32-manifest-preparation-v2.json')
    manifest.update(label='e2b_attention_bmm_alignment_head0_compensated_resume_20261008_gpu1_v1',
        command=[str(root / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--run', '--plan', str(plan_path), '--output', '{output}'],
        decision=prep['decision'], hold_reason=prep['hold_reason'],
        source_sha256={**prep['source_sha256'], str(worker.PREP): original.sha(worker.PREP)})
    manifest_path = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated-manifest-preparation-v1.json'
    original.write(manifest_path, manifest)
    print(json.dumps(dict(status=proof['status'], peak_RSS_bytes=hwm, wall_seconds=time.monotonic() - began,
        preparation_sha256=original.sha(worker.PREP), manifest_sha256=original.sha(manifest_path),
        proof_sha256=original.sha(proof_path), worker_sha256=original.sha(worker.__file__), source_pins=len(prep['source_sha256']))))


if __name__ == '__main__':
    prepare()
