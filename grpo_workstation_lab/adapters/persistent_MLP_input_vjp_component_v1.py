"""Owned actual-weight 1/1024/575-row B/persistent/B diagnostic; no model/step."""
import argparse
import gc
from types import FunctionType

import actual_MLP_dense_cache_BCB_component_v2 as ownership
import persistent_MLP_input_vjp_megakernel_v2 as backend

ROOT, LAB, shared = ownership.ROOT, ownership.LAB, ownership.shared
Path, os, time = ownership.Path, ownership.os, ownership.time
IDENT = 'PERSISTENTMLPVJPCOMPONENT5090V1'
UNIT = 'grpo-lab-persistentmlpvjpcomponent5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/persistent_MLP_input_vjp_component_v1.json'
ORDER = ('baseline_before', 'candidate', 'baseline_after')
CASES = (1, 1024, 575)
CONTRACT = {'layer': 5, 'cases': list(CASES), 'K': 21504, 'N': 5376,
    'dtype': 'bfloat16', 'seed_base': 32700, 'measured_order': list(ORDER),
    'deterministic_algorithms': True, 'deterministic_warn_only': False,
    'bf16_reduced_precision_reduction': False, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
    'outputs': ['gate_input_gradient', 'up_input_gradient', 'sum_input_gradient'],
    'first_launch_and_compile_separate_charged_setup': True,
    'stop_on_first_strict_byte_failure': True, 'optimizer_steps': 0, 'full_model_loaded': False,
    'input_scope': 'Actual immutable layer5 gate/up full BF16 operands; fixed seeded BF16 cotangents. Standalone input VJP only; no autograd pair integration.'}


def preflight(path):
    manifest = shared.read_json(path)
    shared.require(manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['component_contract'] == CONTRACT and manifest['optimizer_steps'] == 0
        and manifest['optimizer_admission'] is False and manifest['full_model_loaded'] is False,
        'Exact optional persistent component scope required')
    for relative, digest in manifest['source_sha256'].items():
        shared.require(shared.digest(ROOT / relative) == digest, 'Pinned persistent source changed: ' + relative)
    shared.require(manifest['model_identity_receipt'] == str(ownership.ownership.RECEIPT.relative_to(ROOT)),
        'Exact current boot third model receipt required')
    shared.model_identity(ownership.ownership.RECEIPT)
    receipt = ownership.receipt_gate(manifest)
    expected = {**shared.read_json(ownership.CONFIG)['resource_request'], 'artifact_root': str(OUT), 'ports': [29812]}
    shared.require(manifest['resource_request'] == expected, 'Exact GPU5/4GiB CUDA/whole8GiB/2CPU/300s required')
    argv = manifest['command']; entry = argv.index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    shared.require(argv[entry:] == [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nnodes=1',
        '--nproc-per-node=1', '--max-restarts=0', '--master-addr=127.0.0.1', '--master-port=29812',
        str(Path(__file__).resolve()), '--manifest', str(OUT / 'manifest.json')]
        and 'CUDA_VISIBLE_DEVICES=5' in argv and 'CUBLAS_WORKSPACE_CONFIG=:4096:8' in argv,
        'Exact one-rank source-bound persistent child command required')
    return manifest, receipt


execution_gate = FunctionType(ownership.execution_gate.__code__, {**ownership.execution_gate.__globals__, **globals()})
memory_snapshot = FunctionType(ownership.memory_snapshot.__code__, {**ownership.memory_snapshot.__globals__, 'OUT': OUT})


def require_cuda_peak(timing):
    shared.require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * 2**30,
        'Actual component CUDA peak exceeded4GiB')


def output_checks(reference, actual):
    import torch
    labels = CONTRACT['outputs']
    shared.require(set(actual) == set(reference) == set(labels), 'All two producers and sum required')
    shared.require(all(value.dtype == torch.bfloat16 and value.shape == reference[label].shape
        and torch.isfinite(value).all().item() for label, value in actual.items()), 'Full finite BF16 outputs required')
    checks = {}
    for label in labels:
        left, right = reference[label].reshape(-1), actual[label].reshape(-1)
        reference_square = actual_square = delta_square = product = 0.
        raw_changed = 0
        for begin in range(0, left.numel(), 1024**2):
            a, b = left[begin:begin + 1024**2], right[begin:begin + 1024**2]
            raw_changed += int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
            a, b = a.double(), b.double()
            reference_square += float((a * a).sum()); actual_square += float((b * b).sum())
            delta_square += float(((a - b) ** 2).sum()); product += float((a * b).sum())
        checks[label] = {**ownership.byte_compare(reference[label], actual[label]), 'raw_changed_values': raw_changed,
            'relative_l2': (delta_square / reference_square) ** .5 if reference_square else None,
            'cosine': product / (reference_square * actual_square) ** .5 if reference_square and actual_square else None,
            'norm_metrics_scope': 'Diagnostic classification only; strict raw equality remains mandatory'}
    return checks


def measured(cotangents, weights, device, enabled):
    import torch
    shared.require(torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
        'Strict COMMON and original BF16 reduction required')
    torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    result = backend.input_vjp_pair(*cotangents, *weights, enabled=enabled)
    torch.cuda.synchronize(device); elapsed = time.monotonic() - started
    timing = {'seconds': elapsed, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'actual_owned_memory': memory_snapshot(),
        'scope': 'API allocation/zeroing plus compute and candidate counter D2H; output D2H/hash/publication separate'}
    require_cuda_peak(timing)
    values = {label: value.detach().cpu().contiguous() for label, value in zip(CONTRACT['outputs'], result[:3])}
    shared.require(all(tuple(value.shape) == (cotangents[0].shape[0], 5376)
        and value.dtype == torch.bfloat16 and torch.isfinite(value).all().item() for value in values.values()),
        'Actual complete finite BF16 producer and sum geometry required')
    profile = result[3]
    if enabled:
        # This follows the unchanged raw-counter equality guard inside the API.
        profile = {**profile, 'actual_source_bound_completion_host_guard_passed': True,
            'guard_conditions': 'failure_bits==0; completed==tiles; tickets==tasks+workers',
            'independent_raw_counter_capture': False}
    return values, timing, profile


def run_component(path):
    manifest, receipt = execution_gate(path)  # All real ownership checks precede CUDA.
    import torch
    import qat_load_probe as identities
    from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction
    from safetensors.torch import save_file
    shared.require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and int(os.environ['LOCAL_RANK']) == 0 and torch.cuda.device_count() == 1, 'One admitted GPU5 rank required')
    torch.cuda.set_device(0); device = torch.device('cuda', 0)
    expected = (identities.EXPECTED_GPUS[5],)
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected,
        'assert_rank_gpu_identity': assertion})(0)
    capability = torch.cuda.get_device_capability(device)
    shared.require(capability == (12, 0), 'This exact owner is the RTX5090 sm120 diagnostic only')
    metadata = {**identity, 'actual_compute_capability': list(capability), 'hardware_profile': 'RTX5090_sm120_only',
        'rank': 0, 'worker_pid': os.getpid(), 'worker_start_ticks':
        int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]), 'invocation_id': os.environ['INVOCATION_ID'],
        'manifest_sha256': shared.digest(path), 'source_sha256': manifest['source_sha256'],
        'contract': CONTRACT, 'optimizer_steps': 0}
    shared.new_json(OUT / 'rank_0_started.json', metadata)
    cases, weights, cotangents = {}, None, None
    setup_start = time.monotonic()
    active_case, active_phase = None, 'operand_setup'
    try:
        subset = {**receipt, 'copied_operands': {name: record for name, record in receipt['copied_operands'].items()
            if name.split('.')[-2] in ('gate_proj', 'up_proj')}}
        with ownership.mapped_dense(subset) as dense, full_precision_bf16_reduction():
            weights = tuple(dense[name].to(device) for name in ('gate_proj', 'up_proj'))
            weight_hashes = {name: shared.tensor_sha(value) for name, value in zip(('gate_proj', 'up_proj'), weights)}
            shared.require(weight_hashes == {name.split('.')[-2]: record['sha256']
                for name, record in subset['copied_operands'].items()}, 'Actual resident full BF16 operands differ')
            shared.require(torch.cuda.mem_get_info(device)[0] >= 2**30, 'Actual post-weight driver free reserve1GiB required')
            torch.cuda.synchronize(device)
            setup = {'seconds': time.monotonic() - setup_start, 'mapped_actual_weight_bytes': 462422016,
                'actual_resident_weight_sha256': weight_hashes,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'actual_owned_memory': memory_snapshot(),
                'scope': 'Actual gate/up file verification/read-only mappings and identical resident full operands; charged setup'}
            require_cuda_peak(setup)
            passed = True
            for rows in CASES:
                active_case = rows
                generator = torch.Generator(device='cpu').manual_seed(CONTRACT['seed_base'] + rows)
                cpu = tuple((torch.randn((rows, 21504), generator=generator) / 128).to(torch.bfloat16) for _ in range(2))
                hashes = {name: shared.tensor_sha(value) for name, value in zip(('dGate', 'dUp'), cpu)}
                cotangents = tuple(value.to(device) for value in cpu)
                shared.require(hashes == {name: shared.tensor_sha(value) for name, value in zip(('dGate', 'dUp'), cotangents)},
                    'Actual resident seeded cotangents differ')
                # Compile/first launches are charged explicitly and not timed as steady calls.
                first_launch = {}
                for label, enabled in (('baseline_first', False), ('persistent_compile_first', True)):
                    active_phase = label
                    values, timing, profile = measured(cotangents, weights, device, enabled)
                    first_launch[label] = {'timing': timing, 'profile': profile}; del values
                saved, runs = {}, {}
                for label, enabled in zip(ORDER, (False, True, False)):
                    active_phase = label
                    saved[label], timing, profile = measured(cotangents, weights, device, enabled)
                    target = OUT / (f'M{rows}_' + label + '.safetensors')
                    shared.require(not target.exists(), 'Create-only actual two producer and sum outputs required')
                    save_file(saved[label], str(target))
                    runs[label] = {'timing': timing, 'profile': profile,
                        'raw_tensors': {'path': str(target), 'sha256': shared.digest(target)},
                        'tensor_sha256': {key: shared.tensor_sha(value) for key, value in saved[label].items()}}
                    shared.new_json(OUT / (f'M{rows}_' + label + '_phase.json'),
                        {**metadata, 'rows': rows, 'phase': label, 'cotangent_sha256': hashes, **runs[label]})
                checks = {label: output_checks(saved['baseline_before'], saved[label]) for label in ('candidate', 'baseline_after')}
                shared.require(hashes == {name: shared.tensor_sha(value) for name, value in zip(('dGate', 'dUp'), cotangents)}
                    and weight_hashes == {name: shared.tensor_sha(value) for name, value in zip(('gate_proj', 'up_proj'), weights)},
                    'Resident operand/cotangent bytes changed during component calls')
                case_pass = all(test['exact_equal'] and test['raw_bytes_exact'] for pair in checks.values() for test in pair.values())
                cases[str(rows)] = {'rows': rows, 'cotangent_sha256': hashes, 'first_launch_charged_setup': first_launch,
                    'runs': runs, 'checks': checks, 'strict_byte_pass': case_pass, 'actual_owned_memory': memory_snapshot()}
                shared.new_json(OUT / f'M{rows}_result.json', {**metadata, **cases[str(rows)]})
                del saved, runs, cpu; cotangents = None; gc.collect()
                if not case_pass:
                    passed = False; break
            weights = None
        require_cuda_peak({'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)})
        shared.new_json(OUT / 'rank_0_result.json', {**metadata, 'status': 'strict_component_pass' if passed else 'strict_component_failed',
            'strict_component_pass': passed and list(cases) == ['1', '1024', '575'], 'cases': cases, 'setup': setup,
            'actual_owned_memory': memory_snapshot(), 'full_model_or_autograd_pair_qualified': False,
            'RTX4090_runtime_qualified': False, 'full32k_or_full144_qualified': False,
            'end_to_end_50_percent_less_elapsed_verified': False})
    except Exception:
        shared.new_json(OUT / 'rank_0_failed.json', {**metadata, 'active_rows': active_case, 'active_phase': active_phase,
            'elapsed_since_operand_setup_started': time.monotonic() - setup_start,
            'traceback': ownership.ownership.previous.traceback.format_exc()})
        raise
    finally:
        weights = cotangents = None; gc.collect()


run = FunctionType(ownership.run.__code__, {**ownership.run.__globals__, '_run': run_component})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
