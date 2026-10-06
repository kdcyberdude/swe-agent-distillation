"""Synthetic single-GPU roof calibration; CPU-dry by default.

ROOT must launch this only in a separately owned probe after the active cycle
closes. This leaf does not acquire a lease, start workers, set clocks, measure
NCCL, or qualify training math. All buffers are synthetic; no model is loaded.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import time


COPY_BYTES = 512 * 1024 * 1024
DEVICE_CAP_BYTES = 4 * 1024 ** 3
GEMM_SHAPES = ((8192, 8192, 8192), (1024, 21504, 5376), (1024, 5376, 21504))


def plan():
    return {
        'kind': 'hardware_roofline_microbench_v1', 'execute': False,
        'requires_ROOT_owned_probe_after_active_cycle_closed': True,
        'one_visible_physical_GPU_indices': list(range(6)),
        'maximum_torch_reserved_device_bytes': DEVICE_CAP_BYTES,
        'caller_device_context_reserve_bytes': 1024 ** 3,
        'maximum_pinned_host_bytes': COPY_BYTES,
        'warmup_calls': 3, 'timed_calls': 10,
        'BF16_GEMM_shapes_M_K_N': [list(x) for x in GEMM_SHAPES],
        'BF16_accumulation': 'FP32; allow_bf16_reduced_precision_reduction=False',
        'COMMON': {'deterministic_algorithms': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
            'allow_tf32': False},
        'device_copy_bytes_per_call': COPY_BYTES,
        'device_copy_logical_DRAM_read_plus_write_bytes': 2 * COPY_BYTES,
        'PCIe_copy_bytes_per_direction_per_call': COPY_BYTES,
        'synthetic_bytes_are_not_counter_measured_DRAM_or_PCIe_traffic': True,
        'timers': ['CUDA events per call', 'host enqueue plus completion wait per call'],
        'not_measured': ['attention/FastF32', 'NCCL/SHM', 'all-six link contention',
            'clock averages', 'full cycle', 'model numerical compatibility'],
    }


def measure(physical_index):
    if physical_index not in range(6) or os.environ.get('CUDA_VISIBLE_DEVICES') != str(physical_index):
        raise ValueError('ROOT must expose exactly the selected physical GPU0..5')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Set original COMMON CUBLAS_WORKSPACE_CONFIG before Python starts')
    import torch  # Never imported by the default dry path.
    if torch.cuda.device_count() != 1:
        raise ValueError('One visible GPU required; no multi-GPU launcher in this leaf')
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    if props.name not in ('NVIDIA GeForce RTX 5090', 'NVIDIA GeForce RTX 4090'):
        raise ValueError('Only the selected desktop cards are in this plan')
    torch.cuda.reset_peak_memory_stats()

    def timed(name, call, work, unit):
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        device_seconds, host_seconds = [], []
        for _ in range(10):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            host_start = time.perf_counter()
            start.record()
            call()
            end.record()
            end.synchronize()
            host_seconds.append(time.perf_counter() - host_start)
            device_seconds.append(start.elapsed_time(end) / 1000)
        event_median = statistics.median(device_seconds)
        return {'phase': name, 'work_per_call': work, 'work_unit': unit,
            'CUDA_event_seconds': device_seconds, 'host_completion_seconds': host_seconds,
            'CUDA_event_median_seconds': event_median,
            'host_completion_median_seconds': statistics.median(host_seconds),
            'CUDA_event_median_work_per_second': work / event_median}

    def release():
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    results = []
    with torch.inference_mode():
        for m, k, n in GEMM_SHAPES:
            a = torch.full((m, k), .01, device='cuda', dtype=torch.bfloat16)
            weight = torch.full((n, k), .02, device='cuda', dtype=torch.bfloat16)
            output = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
            row = timed('BF16_mm', lambda: torch.mm(a, weight.t(), out=output),
                2 * m * n * k, 'dense_FMA_equals_two_FLOPs')
            row.update({'M': m, 'K': k, 'N': n,
                'output_00_outside_timer': float(output[0, 0]),
                'allocated_operand_bytes': 2 * (m * k + n * k + m * n),
                'backend': 'PyTorch CUDA mm dispatch; selected cuBLAS kernel not traced'})
            results.append(row)
            del a, weight, output
            release()
        source = torch.empty(COPY_BYTES, device='cuda', dtype=torch.uint8)
        target = torch.empty_like(source)
        source.fill_(7)
        results.append(timed('device_copy', lambda: target.copy_(source),
            2 * COPY_BYTES, 'logical_read_plus_write_bytes'))
        del source, target
        release()
        host = torch.empty(COPY_BYTES, dtype=torch.uint8, pin_memory=True)
        host.fill_(11)
        device = torch.empty(COPY_BYTES, dtype=torch.uint8, device='cuda')
        results.append(timed('pinned_H2D', lambda: device.copy_(host, non_blocking=True),
            COPY_BYTES, 'payload_bytes'))
        results.append(timed('pinned_D2H', lambda: host.copy_(device, non_blocking=True),
            COPY_BYTES, 'payload_bytes'))
        del host, device
        release()
    peak_reserved = torch.cuda.max_memory_reserved()
    if peak_reserved > DEVICE_CAP_BYTES:
        raise ValueError('Probe exceeded its Torch reserved-device cap')
    return {**plan(), 'execute': True, 'physical_index': physical_index,
        'torch_version': torch.__version__, 'torch_git': torch.version.git_version,
        'torch_CUDA_version': torch.version.cuda, 'GPU_name': props.name,
        'SM_count': props.multi_processor_count, 'compute_capability': [props.major, props.minor],
        'total_device_bytes': props.total_memory,
        'torch_peak_allocated_device_bytes': torch.cuda.max_memory_allocated(),
        'torch_peak_reserved_device_bytes': peak_reserved, 'results': results,
        'hardware_absolute_ceiling_or_training_qualification': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--physical-index', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    result = measure(args.physical_index) if args.execute else plan()
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        with args.output.open('x') as handle:
            handle.write(text)
    else:
        print(text, end='')
    return result


if __name__ == '__main__':
    main()
