"""Bounded stdlib held launch packet; no GPU or reference evaluation."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_launch as worker


def prepare():
    began = time.monotonic()
    original, here = worker.original, worker.HERE
    original.require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
                     and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'CPU46 empty CUDA/math1')
    audit_path = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated16-readout-result-v1.json'
    audit = original.read(audit_path)
    original.require(audit['status'] == 'ACTUAL_NEUMAIER_AV_DQ_PASS_K16_STOPPED_SLOWER'
                     and audit['actual_owned_import_closure_complete'] is True and audit['actual_receipt_and_declared_archives_pass'] is True
                     and all(c['numerical']['BF16_chunk32_FP32_Neumaier']['coordinate_and_each_row_gates_pass'] for c in audit['cases']), 'Earned same-input Neumaier gates')
    prep = original.read(worker.previous.PREP)
    pins = dict(prep['source_sha256'])
    for path in (Path(worker.__file__), Path(__file__).resolve(), audit_path,
                 here / 'e2b_attention_bmm_alignment_resume_20261008_compensated16_readout.py',
                 here / 'e2b-attention-bmm-alignment-resume-20261008-compensated16-readout-CPU-receipt-v1.json',
                 worker.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/triton/compiler/compiler.py'):
        pins[str(path)] = original.sha(path)
    for row in audit['owned_module_inventory'].values():
        original.require(pins.get(row['path']) == row['sha256'], 'Actual qualified arithmetic source remains pinned')
    prep.update(schema='e2b_attention_bmm_compensated_launch_preparation_v1', source_sha256=pins,
        worker=str(Path(worker.__file__)), worker_sha256=original.sha(worker.__file__), policy=json.loads(json.dumps(worker.POLICY)),
        source_fork_sha256=hashlib.sha256(worker.source().encode()).hexdigest(),
        decision='Keep qualified BF16/BK16/K32 Neumaier arithmetic and test exactly two launch variants64x64 with4/8warps against current32x64-w4 and native controls. Can larger M tiling reduce B-load/control overhead enough to beat native? Original strict gates, casts unchanged, output allocation included; retain shared actual represented F64 references and actually launched compiled resource/binary hashes outside timing.',
        previous_operation_diagnostic=dict(path=str(audit_path), sha256=original.sha(audit_path)),
        arithmetic_hypothesis='K32 Neumaier passes both exact actual-head AV/dQ budgets with0 coordinate/row/zero failures; launch sizes preserve the same two BK16 dot steps, K32 partial reset, Neumaier source and represented operands. Any layout-dependent numerical effect must still pass the original gates.',
        performance_hypothesis='Current32x64-w4 Neumaier is1.0881/1.0788x native on AV/dQ. Doubling M per CTA halves N512 B-tile reuse across M blocks and reduces CTA/control work;4warps may raise registers,8warps may reduce occupancy pressure. Register/spill/shared metadata is retained to distinguish this measured tradeoff. No guaranteed speed or hardware-ceiling claim.',
        reference_reuse='Prior screens did not save reference vectors. This screen must generate each unchanged represented F64 reference once, then save the two arrays and binding for subsequent reuse; about60.9MB total, protected64MiB cap.',
        expected_actual_owned_unique_files=15, maximum_new_JIT_variants=2, total_Neumaier_launch_variants=3,
        compiled_metadata_outside_timing=True, retain_shared_F64_references=True,
        hold_reason='Root source/live-owner/resource admission required; launch-only hypotheses; current numerical gates are head0-only')
    prep.pop('CPU_source_proof', None)
    code = worker.source()
    compile(Path(worker.__file__).read_text(), str(worker.__file__), 'exec')
    compile(code, str(worker.__file__) + ':generated', 'exec')
    original.require(code.count('neumaier_mm(a, b,') == 3 and code.count('reference = torch.mm(a.double(), b.double())') == 1
                     and code.index('owned_modules = guard_owned_modules(plan)') < code.index('torch.cuda.set_per_process_memory_fraction'), 'Fixed arithmetic/launch count and owned guard')
    admitted = copy.deepcopy(prep)
    admitted.update(default_off=False, dispatch_allowed=True, hold_reason=None, root_source_admission=dict(path='/proof/root-review.json', sha256='0' * 64))
    admitted['source_sha256']['/proof/root-review.json'] = '0' * 64
    contract = worker.previous.previous.previous.plan_contract
    contract(prep, admitted)
    bad = copy.deepcopy(admitted)
    bad['policy']['coordinate_BF16_ULP'] = 2.0
    try:
        contract(prep, bad)
    except ValueError:
        pass
    else:
        raise ValueError('Tolerance change accepted')
    inventory = worker.prior.guard_owned_modules(prep)
    original.require(all(name not in sys.modules for name in ('torch', 'numpy', 'triton')), 'Stdlib source preparation only')
    inert = subprocess.run([sys.executable, str(worker.__file__)], capture_output=True, text=True, timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False, framework_GPU_HTTP_calls=0), 'Inert default CLI')
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * 1024
    original.require(hwm <= 200 * 2**20 and time.monotonic() - began <= 120, 'Bounded CPU preparation')
    proof_path = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated-launch-CPU-proof-v1.json'
    original.write(proof_path, dict(status='HELD_LAUNCH_SOURCE_PASS_GPU_PENDING', worker_sha256=original.sha(worker.__file__),
        source_fork_sha256=prep['source_fork_sha256'], CPU_affinity=[46], CUDA_VISIBLE_DEVICES='', math_threads=1,
        peak_RSS_bytes=hwm, wall_seconds=time.monotonic() - began, source_only=True, default_CLI_inert=True,
        original_tolerance_change_rejected=True, owned_CPU_inventory=inventory, launch_configuration=worker.CONFIG))
    prep['CPU_source_proof'] = dict(path=str(proof_path), sha256=original.sha(proof_path))
    prep['source_sha256'][str(proof_path)] = original.sha(proof_path)
    original.write(worker.PREP, prep)
    plan_path = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated-launch-admitted-plan-v1.json'
    manifest = original.read(here / 'e2b-attention-bmm-alignment-resume-20261008-compensated16-manifest-preparation-v1.json')
    manifest.update(label='e2b_attention_bmm_alignment_head0_compensated_launch_resume_20261008_gpu1_v1',
        command=[str(worker.ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--run', '--plan', str(plan_path), '--output', '{output}'],
        decision=prep['decision'], hold_reason=prep['hold_reason'], source_sha256={**prep['source_sha256'], str(worker.PREP): original.sha(worker.PREP)})
    manifest_path = here / 'e2b-attention-bmm-alignment-resume-20261008-compensated-launch-manifest-preparation-v1.json'
    original.write(manifest_path, manifest)
    print(json.dumps(dict(preparation_sha256=original.sha(worker.PREP), manifest_sha256=original.sha(manifest_path),
        worker_sha256=original.sha(worker.__file__), proof_sha256=original.sha(proof_path), source_pins=len(pins), peak_RSS_bytes=hwm)))


if __name__ == '__main__':
    prepare()
