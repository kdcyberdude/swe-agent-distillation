"""Root-only local attention component; no model, optimizer or policy claim."""
import argparse
import os
from pathlib import Path
import time
import traceback
from types import FunctionType, SimpleNamespace

import kv_accumulator_attention_component_v1 as reused
import gemma_efficient_kernel_probe_v1 as screen

ROOT, LAB = reused.ROOT, reused.LAB
CONTRACT = {'baseline': 'gemma_tiled_efficient_training_v8', 'candidate': 'gemma_local_head8_attention_v1',
    'cases': [{'length': length, 'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024}
              for length in (2053, 32768)],
    'dtype': 'bfloat16', 'scaling': 1.0, 'query_chunk': 1024,
    'local_GQA2_backward_query_heads': 8, 'global_and_other_GQA_backward_query_heads': 4,
    'activation_storage': 'pageable_save_on_cpu', 'seed_base': 2026100411,
    'execution_order': ['baseline_first', 'candidate_first', 'candidate_after_warm', 'baseline_after_warm'],
    'same_inputs_and_cotangent_for_all_runs': True, 'strict_bitwise_forward_dQ_dK_dV': True,
    'kernel_screen': {'length': 33, 'reference': 'Torch MATH BF16', 'gate': screen.GATE},
    'deterministic_algorithms': True, 'matmul_allow_tf32': False,
    'input_scope': 'Independent asymmetric synthetic BF16 attention inputs at actual local Gemma geometry; no actual actor QKV.',
    'optimizer_steps': 0, 'full_model_loaded': False, 'exact_native_backward_claim': False,
    'whole_cycle_elapsed_claim': False}


def loop_model(case, chunk):
    calls = transfers = byte_count = 0
    for start in reversed(range(0, case['length'], 1024)):
        end = min(start + 1024, case['length'])
        begin = max(0, start - case['window'] + 1)
        for head in reversed(range(0, case['kv_heads'], chunk // 2)):
            stop = min(head + chunk // 2, case['kv_heads'])
            calls += 1
            transfers += 2
            byte_count += (stop - head) * (end - begin) * case['dimension'] * 8
    return {'autograd_calls': calls, 'KV_D2H_calls': transfers, 'KV_D2H_bytes': byte_count,
            'scope': 'Exact loop-shape accounting, not an actual profiler measurement.'}


def strict_compare(reference, actual):
    result = reused.strict_compare(reference, actual)
    return {**result, 'numeric_exact_equal': result['exact_equal'],
            'exact_equal': reused.shared.tensor_sha(reference) == reused.shared.tensor_sha(actual),
            'exact_equal_scope': 'Raw tensor bytes, including signed zero; dtype/shape and finite values checked separately.'}


def execution_gate(path):
    import sys
    sys.path.insert(0, str(LAB / 'orchestration'))
    import launch_local_head8_attention_component_parent_v1 as parent
    manifest = parent.preflight_manifest(path)
    index = manifest['resource_request']['physical_gpu_indices'][0]
    if (Path(path).resolve() != Path(manifest['resource_request']['artifact_root']) / 'manifest.json'
            or os.environ.get('QAT_LAB_GPU_LEASE') != '1' or os.environ.get('WORLD_SIZE') != '1'
            or os.environ.get('LOCAL_RANK') != '0' or os.environ.get('CUDA_VISIBLE_DEVICES') != str(index)
            or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID'):
        raise RuntimeError('Exact root-owned single-5090 component lease required')
    out = Path(manifest['resource_request']['artifact_root'])
    admission = parent.controls.load(out / 'parent_admission_v1.json')
    if admission.get('root_authorized_once') is not True or admission['manifest_sha256'] != parent.p.sha(path):
        raise RuntimeError('Exact original root admission required')
    deadline = time.monotonic() + 30
    while not (out / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = parent.controls.load(out / 'parent_owned_v1.json')
    import qat_bf16_context32k_backward_v5 as ownership
    FunctionType(ownership.original_owner_gate.__code__, {**ownership.__dict__,
        'UNIT': manifest['unit'], 'RUN_ID': manifest['id']})(manifest, owner)
    return manifest, owner


def kernel_screen(backend, device):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    case = {**CONTRACT['cases'][0], 'length': CONTRACT['kernel_screen']['length']}
    values, dy = reused.inputs(case, CONTRACT['seed_base'] + 2)
    leaves = [value.to(device).requires_grad_() for value in values]
    upstream = dy.to(device)
    positions = torch.arange(case['length'], device=device)
    mask = ((positions[None, :] <= positions[:, None]) &
            (positions[None, :] > positions[:, None] - case['window']))[None, None]
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        reference = torch.nn.functional.scaled_dot_product_attention(leaves[0],
            leaves[1].repeat_interleave(2, 1), leaves[2].repeat_interleave(2, 1),
            attn_mask=mask, is_causal=False, scale=1.).transpose(1, 2)
        expected = torch.autograd.grad(reference, leaves, upstream)
    module = SimpleNamespace(sliding_window=1024, num_key_value_groups=2, is_causal=True)
    output = backend.tiled_attention_forward(module, *leaves, backend.TrainingMask(case['length'], 1024), scaling=1.)[0]
    gradients = torch.autograd.grad(output, leaves, upstream)
    differences = {'output': screen.metrics(output, reference),
        **{name: screen.metrics(actual, target) for name, actual, target in zip(('q', 'k', 'v'), gradients, expected)}}
    return {'length': case['length'], 'differences': differences, 'gate': screen.GATE,
            'passes_existing_kernel_gate': screen.passes_gate(differences),
            'scope': 'Short33 MATH component screen only; not exact native attention backward.'}


def run(path):
    manifest, owner = execution_gate(path)  # Full ownership/source gate before CUDA initialization.
    import torch
    import qat_load_probe as identities
    import gemma_tiled_efficient_training_v8 as baseline
    import gemma_local_head8_attention_v1 as candidate
    out = Path(manifest['resource_request']['artifact_root'])
    index = manifest['resource_request']['physical_gpu_indices'][0]
    torch.cuda.set_device(0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one selected CUDA device required')
    expected = (identities.EXPECTED_GPUS[index],)
    check = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__,
        'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': check})(0)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    prop = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(4 * 2**30 / prop.total_memory, 0)
    metadata = {'id': manifest['id'], 'original_owner': owner, 'actual_GPU_identity': identity,
        'worker_pid': os.getpid(), 'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'contract': CONTRACT, 'CUDA_memory_allocator_cap_bytes': 4 * 2**30,
        'full_model_loaded': False, 'optimizer_steps': 0, 'exact_native_backward_claim': False}
    reused.shared.new_json(out / 'started.json', metadata)
    rows = []
    try:
        if candidate._LocalHead8Backward.forward is not baseline._ReleasedInputsBackward.forward:
            raise RuntimeError('Exact inherited attention8 forward changed')
        for case_index, case in enumerate(CONTRACT['cases']):
            inputs, dy = reused.inputs(case, CONTRACT['seed_base'] + case_index)
            hashes = {label: reused.shared.tensor_sha(value) for label, value in zip(('Q', 'K', 'V', 'upstream'), (*inputs, dy))}
            reference = None
            runs = []
            for label in CONTRACT['execution_order']:
                backend = baseline if label.startswith('baseline') else candidate
                outputs, timing = reused.measured(backend, case, inputs, dy, torch.device('cuda:0'))
                if reference is None:
                    reference = [value.detach().cpu() for value in outputs]
                checks = {name: strict_compare(ref, actual) for name, ref, actual in
                          zip(('forward', 'dQ', 'dK', 'dV'), reference, outputs)}
                timing['peak_including_inspection_bytes'] = torch.cuda.max_memory_allocated(0)
                if max(timing['peak_including_inspection_bytes'], timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) > 4 * 2**30:
                    raise RuntimeError('Actual component CUDA allocated/reserved peak exceeded4GiB')
                runs.append({'label': label, 'timing': timing, 'checks_vs_first_baseline': checks,
                    'all_forward_and_input_gradients_bitwise': all(row['exact_equal'] for row in checks.values())})
                del outputs
            after = {label: reused.shared.tensor_sha(value) for label, value in zip(('Q', 'K', 'V', 'upstream'), (*inputs, dy))}
            if after != hashes:
                raise RuntimeError('Original CPU inputs or cotangent changed')
            row = {'case': case, 'input_sha256_before': hashes, 'input_sha256_after': after, 'runs': runs,
                   'strict_component_pass': all(item['all_forward_and_input_gradients_bitwise'] for item in runs),
                   'loop_accounting': {'baseline4': loop_model(case, 4), 'candidate8': loop_model(case, 8)},
                   'whole_cycle_elapsed_claim': False}
            reused.shared.new_json(out / f'case_{case_index}_result.json', {**metadata, **row})
            rows.append(row)
            del reference, inputs, dy
            torch.cuda.empty_cache()
        short = kernel_screen(candidate, torch.device('cuda:0'))
        if max(torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0)) > 4 * 2**30:
            raise RuntimeError('Actual peak including short MATH screen exceeded4GiB')
        passed = all(row['strict_component_pass'] for row in rows) and short['passes_existing_kernel_gate']
        reused.shared.new_json(out / 'result.json', {**metadata, 'status': 'strict_component_pass' if passed else 'strict_component_failed',
            'strict_component_pass': passed, 'cases': rows, 'kernel_screen': short,
            'actual_peak_allocated_bytes_after_kernel_screen': torch.cuda.max_memory_allocated(0),
            'actual_peak_reserved_bytes_after_kernel_screen': torch.cuda.max_memory_reserved(0),
            'integration_requires_actual_fullmodel32k_capacity_gate': True,
            'whole_model_or_policy_qualified': False, 'end_to_end_50_percent_less_elapsed_verified': False})
    except Exception as error:
        reused.shared.new_json(out / 'failed.json', {**metadata, 'error': repr(error), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
