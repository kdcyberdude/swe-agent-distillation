"""One attention8/accumulator pair per independent 5090; component evidence only."""
import argparse
import math
import os
from pathlib import Path
import time
import traceback
from types import FunctionType, SimpleNamespace

import marlin_cache_discriminator_v1 as shared

ROOT, LAB = shared.ROOT, shared.LAB
IDENT = 'KVACCUMULATORATTENTION5090V1'
UNIT = 'grpo-lab-kvaccumulatorattention5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/kv_accumulator_attention_component_v1.json'
CONTRACT = {'baseline': 'gemma_tiled_efficient_training_v8',
    'candidate': 'gemma_kv_accumulator_attention_v1', 'dtype': 'bfloat16',
    'input_scope': 'Independent asymmetric synthetic BF16 Q/K/V and upstream gradients at actual Gemma text dimensions; no captured full Q/K/V available.',
    'cases': [{'rank': 0, 'layer_type': 'full_attention', 'length': 32768, 'query_heads': 32, 'kv_heads': 4, 'dimension': 512, 'window': None},
              {'rank': 1, 'layer_type': 'sliding_attention', 'length': 32768, 'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024},
              {'rank': 2, 'layer_type': 'full_attention', 'length': 2053, 'query_heads': 32, 'kv_heads': 4, 'dimension': 512, 'window': None}],
    'query_chunk': 1024, 'backward_query_head_chunk': 4, 'scaling': 1.0,
    'activation_storage': 'pageable_save_on_cpu', 'warmup_length': 33,
    'timed_pairs_per_rank': 1, 'rank2_forced_fallback_check': True,
    'strict_bitwise_forward_and_input_gradients': True, 'optimizer_steps': 0,
    'full_model_loaded': False, 'end_to_end_speed_claim': False}


def addition_order(case, kv_first):
    groups = case['query_heads'] // case['kv_heads']
    heads = list(reversed(range(0, case['kv_heads'], max(1, 4 // groups))))
    starts = list(reversed(range(0, case['length'], 1024)))
    result = {head: [] for head in heads}
    pairs = ((head, start) for head in heads for start in starts) if kv_first else ((head, start) for start in starts for head in heads)
    for head, start in pairs:
        stop = min(head + max(1, 4 // groups), case['kv_heads'])
        for query in reversed(range(head * groups, stop * groups, 4)):
            result[head].append((start, query))
    return result


def transfer_model(case):
    length, heads, dim = case['length'], case['kv_heads'], case['dimension']
    groups = case['query_heads'] // heads
    chunk = max(1, 4 // groups)
    baseline_bytes = baseline_flushes = 0
    for start in reversed(range(0, length, 1024)):
        end = min(start + 1024, length)
        begin = 0 if case['window'] is None else max(0, start - case['window'] + 1)
        for head in reversed(range(0, heads, chunk)):
            stop = min(head + chunk, heads)
            calls = math.ceil((stop - head) * groups / 4)
            baseline_bytes += calls * (stop - head) * (end - begin) * dim * 8
            baseline_flushes += calls * 2
    return {'baseline_KV_D2H_bytes_from_exact_loop_shapes': baseline_bytes,
        'baseline_KV_D2H_flushes_from_exact_loop_shapes': baseline_flushes,
        'candidate_expected_KV_D2H_bytes': heads * length * dim * 8,
        'candidate_expected_KV_D2H_flushes': math.ceil(heads / chunk) * 2,
        'largest_accumulator_bytes': min(heads, chunk) * length * dim * 8,
        'scope': 'KV FP32 gradient flushes only; shapes counted from unchanged loops, not a profiler measurement of all traffic.'}


def preflight(path):
    manifest = shared.read_json(path)
    shared.require(manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['component_contract'] == CONTRACT, 'Exact one-pair attention scope required')
    for relative, expected in manifest['source_sha256'].items():
        shared.require(shared.digest(ROOT / relative) == expected, 'Pinned attention source changed: ' + relative)
    config = shared.read_json(shared.BASE / 'config.json')['text_config']
    shared.require(config['num_attention_heads'] == 32 and config['num_key_value_heads'] == 16
        and config['num_global_key_value_heads'] == 4 and config['head_dim'] == 256
        and config['global_head_dim'] == 512 and config['sliding_window'] == 1024
        and config['layer_types'][0] == 'sliding_attention' and config['layer_types'][5] == 'full_attention',
        'Actual model local/global GQA configuration differs')
    shared.model_identity(ROOT / manifest['model_identity_receipt'])
    req = manifest['resource_request']
    shared.require(req['physical_gpu_indices'] == [0, 1, 5] and req['ports'] == [29795]
        and req['cpu_threads'] == 6 and req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] == 32
        and req['per_gpu_peak_vram_gib_estimate'] == 10 and req['per_gpu_reserve_gib'] == 1
        and req['timeout_seconds'] == 900 and req['docker_slots'] == 0, 'Bounded attention resources differ')
    return manifest, None


def inputs(case, seed):
    import torch
    generator = torch.Generator().manual_seed(seed)
    length, dim = case['length'], case['dimension']
    values = []
    for heads, amplitude, offset in ((case['query_heads'], .125, -.03125), (case['kv_heads'], .25, .0625), (case['kv_heads'], .5, -.125)):
        # Match actual projection view/transposed head strides; distinct distributions
        # prevent a symmetry from hiding swapped or omitted input gradients.
        value = torch.randn((1, length, heads, dim), dtype=torch.bfloat16, generator=generator)
        value.mul_(amplitude).add_(offset)
        values.append(value.transpose(1, 2))
    gradient = torch.randn((1, length, case['query_heads'], dim), dtype=torch.bfloat16, generator=generator).mul_(.375).add_(.015625)
    return values, gradient


def measured(backend, case, cpu_inputs, cpu_gradient, device):
    import torch
    values = [v.to(device).requires_grad_() for v in cpu_inputs]
    dy = cpu_gradient.to(device)
    module = SimpleNamespace(sliding_window=case['window'], num_key_value_groups=case['query_heads'] // case['kv_heads'], is_causal=True)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = time.monotonic()
    events[0].record()
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        output = backend.tiled_attention_forward(module, *values, backend.TrainingMask(case['length'], case['window']),
            scaling=1.0, is_causal=True)[0]
    events[1].record()
    torch.cuda.synchronize(device)
    forward_wall = time.monotonic() - begin
    begin = time.monotonic()
    events[2].record()
    gradients = torch.autograd.grad(output, values, dy)
    events[3].record()
    torch.cuda.synchronize(device)
    timing = {'forward_wall_seconds': forward_wall, 'backward_wall_seconds': time.monotonic() - begin,
        'forward_CUDA_event_ms': events[0].elapsed_time(events[1]),
        'backward_CUDA_event_ms': events[2].elapsed_time(events[3]),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
        'timing_scope': 'One FW/VJP; initial H2D and result inspection excluded; pageable saved-tensor transfers and CPU accumulation included. Event intervals can include stream idle time.'}
    return (output, *gradients), timing


def strict_compare(reference, actual):
    import torch
    shared.require(reference.shape == actual.shape and reference.dtype == actual.dtype, 'Attention result geometry differs')
    ref, value = reference.reshape(-1), actual.reshape(-1)
    changed, maximum, total = 0, 0., 0.
    for begin in range(0, ref.numel(), 4 * 1024**2):
        left = ref[begin:begin + 4 * 1024**2]
        right = value[begin:begin + 4 * 1024**2].detach().cpu()
        delta = (left.float() - right.float()).abs()
        shared.require(bool(torch.isfinite(delta).all()), 'Nonfinite attention forward/VJP result')
        changed += int(delta.count_nonzero())
        maximum = max(maximum, float(delta.max()))
        total += float(delta.double().sum())
    return {'exact_equal': changed == 0, 'changed_values': changed, 'max_abs': maximum, 'mean_abs': total / ref.numel()}


def run(path):
    gate = FunctionType(shared.execution_gate.__code__, {**shared.__dict__, **globals()})
    manifest, _ = gate(path)
    import torch
    import qat_load_probe as identities
    import gemma_tiled_efficient_training_v8 as baseline
    import gemma_kv_accumulator_attention_v1 as candidate
    from unittest.mock import patch
    rank = int(os.environ['LOCAL_RANK'])
    shared.require(rank in range(3) and torch.cuda.device_count() == 3, 'Exactly three independent 5090 ranks required')
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    expected = tuple(identities.EXPECTED_GPUS[i] for i in (0, 1, 5))
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})(rank)
    case = CONTRACT['cases'][rank]
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(), 'invocation_id': os.environ['INVOCATION_ID'],
        'source_sha256': manifest['source_sha256'], 'case': case, 'contract': CONTRACT, 'optimizer_steps': 0}
    shared.new_json(OUT / f'rank_{rank}_started.json', metadata)
    try:
        shared.require(candidate._KVAccumulatedBackward.forward is baseline._ReleasedInputsBackward.forward
            and baseline.QUERY_CHUNK == candidate.QUERY_CHUNK == 1024, 'Original forward/tile configuration changed')
        warm = {**case, 'length': 33}
        warm_inputs, warm_gradient = inputs(warm, 32100 + rank)
        for backend in (baseline, candidate):
            result, _ = measured(backend, warm, warm_inputs, warm_gradient, device)
            del result
        del warm_inputs, warm_gradient
        cpu_inputs, cpu_gradient = inputs(case, 32200 + rank)
        hashes = {label: shared.tensor_sha(value) for label, value in zip(('Q', 'K', 'V', 'upstream'), (*cpu_inputs, cpu_gradient))}
        actual, baseline_timing = measured(baseline, case, cpu_inputs, cpu_gradient, device)
        reference = [value.detach().cpu() for value in actual]
        del actual
        actual, candidate_timing = measured(candidate, case, cpu_inputs, cpu_gradient, device)
        readout = candidate.backward_readout()
        checks = {label: strict_compare(ref, value) for label, ref, value in zip(('forward', 'dQ', 'dK', 'dV'), reference, actual)}
        del actual
        comparison_peak = torch.cuda.max_memory_allocated(device)
        traffic = transfer_model(case)
        shared.require(readout['mode'] == 'kv_block_accumulation'
            and readout['kv_flush_bytes'] == traffic['candidate_expected_KV_D2H_bytes']
            and readout['kv_flushes'] == traffic['candidate_expected_KV_D2H_flushes'], 'Actual candidate flush accounting differs')
        fallback = None
        if rank == 2:
            with patch.object(candidate, 'can_accumulate', return_value=False):
                actual, _ = measured(candidate, case, cpu_inputs, cpu_gradient, device)
            fallback = {'forced_guard_scope': 'Only admission predicate forced false; unchanged attention8 fallback executes on actual GPU.',
                'readout': candidate.backward_readout(),
                'checks': {label: strict_compare(ref, value) for label, ref, value in zip(('forward', 'dQ', 'dK', 'dV'), reference, actual)}}
            del actual
        passed = all(check['exact_equal'] for check in checks.values()) and (fallback is None or all(check['exact_equal'] for check in fallback['checks'].values()))
        actual_peak = max(comparison_peak, torch.cuda.max_memory_allocated(device))
        shared.require(max(actual_peak, baseline_timing['peak_allocated_bytes'], candidate_timing['peak_allocated_bytes']) <= 10 * 1024**3, 'Actual component peak exceeded declared VRAM bound')
        shared.new_json(OUT / f'rank_{rank}_result.json', {**metadata, 'status': 'strict_component_pass' if passed else 'strict_component_failed',
            'strict_component_pass': passed, 'input_sha256': hashes, 'checks': checks, 'fallback': fallback,
            'baseline_timing': baseline_timing, 'candidate_timing': candidate_timing, 'candidate_backward_readout': readout,
            'actual_peak_including_result_inspection_bytes': actual_peak,
            'KV_transfer_model': traffic, 'backward_elapsed_reduction_fraction': 1 - candidate_timing['backward_wall_seconds'] / baseline_timing['backward_wall_seconds'],
            'end_to_end_50_percent_less_elapsed_verified': False, 'whole_model_or_policy_qualified': False})
    except Exception as error:
        shared.new_json(OUT / f'rank_{rank}_failed.json', {**metadata, 'error': repr(error), 'traceback': traceback.format_exc(), 'optimizer_steps': 0})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    run(args.manifest)
