"""Prepare two prospective captures with native operands and complete owned guards."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import ModuleType

import e2b_attention_bmm_alignment_resume_20261008_capture_allheads_v3 as worker


def prepare():
    began = time.monotonic()
    original, here, root = worker.original, worker.HERE, worker.ROOT
    original.require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU46 empty CUDA')
    base = json.loads((here / 'e2b-attention-bmm-alignment-resume-20261008-capture-preparation-v1.json').read_text())
    reader = here / 'e2b_attention_bmm_alignment_resume_20261008_capture_allheads_readout_v3.py'
    runtime_path = root / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache_profile_resume_20261008_v2/worker/critical-profile-runtime-rank5.json'
    runtime = json.loads(runtime_path.read_text())
    original.require(runtime['completed'] is True and runtime['error'] is None and runtime['rank'] == 5 and runtime['capability'] == [12, 0], 'Actual retained original rank5 SM120 provenance')
    fixture_path = root / 'benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json'
    batch = json.loads(fixture_path.read_text())['batches'][0]
    original.require(batch['global_target_tokens'] == 672, 'Original complete global masked-loss normalizer')
    pins = dict(base['source_sha256'])
    for path in (Path(worker.__file__), Path(__file__).resolve(), reader,
                 here / 'e2b_owner_snapshot_v2.py', runtime_path, fixture_path):
        pins[str(path)] = original.sha(path)
    selected = json.loads(Path(base['selected_plan_reference']['path']).read_text())
    forks = {}
    sft_path = selected['sft_worker']
    raw = Path(sft_path).read_text()
    for rank, (n, heads) in worker.CASES.items():
        original.require(len(batch['examples'][rank]['input_ids']) == n and rank in selected['candidate_ranks'], 'Actual original geometry belongs to unchanged selected rank selectors')
        fork = worker.fork_sft(raw, rank)
        original.require(worker.inverse_sft(fork, rank) == raw, 'Only the original four reversible capture seams')
        forks[rank] = hashlib.sha256(fork.encode()).hexdigest()
    for name in ('run', 'install_capture'):
        compile(worker.source(name), str(worker.__file__) + ':' + name, 'exec')
    compile(Path(worker.__file__).read_text(), str(worker.__file__), 'exec')
    compile(reader.read_text(), str(reader), 'exec')
    original.require(all(name not in sys.modules for name in ('torch', 'triton', 'numpy')), 'No framework imports during source preparation')
    pseudo = ModuleType('torch.classes')
    pseudo.__file__ = '_classes.py'
    sys.modules['torch.classes'] = pseudo
    try:
        inventory = worker.guard_owned_modules({'source_sha256': pins})
    finally:
        del sys.modules['torch.classes']
    missing = ModuleType('_capture_missing_owned_source_proof')
    missing.__file__ = str(here / '_capture_missing_owned_source_proof.py')
    sys.modules[missing.__name__] = missing
    try:
        try:
            worker.guard_owned_modules({'source_sha256': pins})
        except FileNotFoundError:
            pass
        else:
            raise ValueError('Missing real owned module was silently accepted')
    finally:
        del sys.modules[missing.__name__]
    inert = subprocess.run([sys.executable, str(worker.__file__)], capture_output=True, text=True, timeout=15)
    original.require(inert.returncode == 0 and not inert.stderr and json.loads(inert.stdout) == dict(dispatch_allowed=False, framework_GPU_HTTP_calls=0), 'Inert default CLI')
    proof_path = here / 'e2b-attention-bmm-alignment-resume-20261008-capture-allheads-CPU-proof-v3.json'
    hwm = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * 1024
    original.require(hwm <= 200 * 2**20 and time.monotonic() - began <= 120, 'Bounded CPU preparation')
    original.write(proof_path, dict(status='HELD_NATIVE_HEAD_CAPTURE_SOURCE_PASS_GPU_PENDING', source_only=True,
        worker_sha256=original.sha(worker.__file__), reader_sha256=original.sha(reader), reversible_original_SFT_forks=forks,
        loss_normalizer_world=6, global_target_tokens=672, original_masks_and_arithmetic_unchanged=True,
        all_heads_generated=False, actual_owned_guard_before_and_after_arithmetic=True, owner_helper_source_pinned=True,
        exact_Torch_classes_pseudo_file_handled=True, missing_real_owned_module_rejected=True, owned_CPU_inventory=inventory,
        native_incoming_QK_alias_required=True, numerical_qualification=False, CPU_affinity=[46], CUDA_VISIBLE_DEVICES='',
        peak_RSS_bytes=hwm, wall_seconds=time.monotonic() - began))
    pins[str(proof_path)] = original.sha(proof_path)
    reports = []
    for rank, (n, heads) in worker.CASES.items():
        label = 'e2b_attention_bmm_alignment_actual_allheads_resume_20261008_gpu1_v3' if rank == 1 else 'e2b_attention_bmm_alignment_actual_geometry_rank5_resume_20261008_gpu1_v3'
        stem = 'capture-allheads' if rank == 1 else 'capture-geometry-rank5'
        prep = copy.deepcopy(base)
        payload = 2 * (2 * len(heads) * n * n + 2 * n * 512 + 2 * len(heads) * n * 512) + 2 * len(heads) * n * 512
        cap = 2**31 if rank == 1 else 2**30
        original.require(payload <= cap - 2**20, 'Bounded native retained payload estimate')
        prep.update(schema='e2b_attention_native_head_capture_preparation_v3', source_sha256=pins,
            worker=str(Path(worker.__file__)), worker_sha256=original.sha(worker.__file__), archive_max_bytes=cap,
            prospective_reader=dict(path=str(reader), sha256=original.sha(reader)),
            CPU_source_contract_proof=dict(path=str(proof_path), sha256=original.sha(proof_path)),
            decision='Retain actual native first-global layer4 AV/dQ represented inputs and outputs plus incoming AV on original batch0 fixture rank' + str(rank) + '. Observe every native contraction and complete local backward; no optimizer update, arithmetic change or full-six gradient claim. Check all actual owned imports before and after arithmetic.',
            expected_payload_bytes=payload, retained_operations=['forward-AV', 'backward-QK-1'], retained_incoming=['incoming-AV'],
            incoming_QK_representation='Exact original incoming gradient view must match retained native dQ A signature; no duplicate dense gradient archive.',
            source_gap_fixed_prospectively='Previously omitted owner helper is now pinned; every actual imported owned module path/hash is enforced and retained before/after arithmetic.',
            geometry_provenance=dict(path=str(runtime_path), sha256=original.sha(runtime_path)),
            dispatch_dependency='One root-admitted G1/1CPU/16GiB host/30GiB added-GPU capture slot after current owned jobs; controlled six-GPU comparisons exclude this capture.')
        prep['source_forks'][sft_path] = forks[rank]
        prep['scope'].update(actual_fixture_rank=rank, input_tokens=n, represented_heads=heads,
                             target_tokens=batch['examples'][rank]['target_tokens'], original_coefficient_masks_unchanged=True)
        prep['prospective_operation_policy']['reference'] = 'Future F64 references use these actual represented BF16 heads and incoming gradients; payload geometry/source/precision must be checked before reuse.'
        admitted = copy.deepcopy(prep)
        admitted.update(default_off=False, dispatch_allowed=True, hold_reason=None, root_source_admission=dict(path='/proof/root-review.json', sha256='0' * 64))
        admitted['source_sha256']['/proof/root-review.json'] = '0' * 64
        original.plan_contract(prep, admitted)
        prep_path = worker.PREPARATIONS[rank]
        original.write(prep_path, prep)
        plan_path = here / ('e2b-attention-bmm-alignment-resume-20261008-' + stem + '-admitted-plan-v3.json')
        mf_path = here / ('e2b-attention-bmm-alignment-resume-20261008-' + stem + '-manifest-preparation-v3.json')
        manifest = dict(label=label, gpus=[1], kind='diagnostic',
            command=[str(root / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--run', '--plan', str(plan_path), '--output', '{output}'],
            cpu_threads=1, worker_threads=1, max_gpu_memory_mib={'1':30720}, max_ram_gib=16, timeout_seconds=210,
            environment={}, diagnostic_timing=True, default_off=True, dispatch_allowed=False, hold_reason=prep['hold_reason'],
            decision=prep['decision'], source_sha256={**pins, str(prep_path):original.sha(prep_path)})
        original.write(mf_path, manifest)
        reports.append(dict(rank=rank, represented_heads=heads, expected_payload_bytes=payload,
            preparation_sha256=original.sha(prep_path), manifest_sha256=original.sha(mf_path)))
    print(json.dumps(dict(status='HELD_NATIVE_HEAD_CAPTURE_SOURCE_PASS_GPU_PENDING', proof_sha256=original.sha(proof_path),
        worker_sha256=original.sha(worker.__file__), reader_sha256=original.sha(reader), cases=reports, source_pins=len(pins), peak_RSS_bytes=hwm)))


if __name__ == '__main__':
    prepare()
