"""Fixed-shape BF16 GEMM/input-VJP timestamp reproduction; no SFT claim."""
import argparse
import json
import os
import sys
import time

T, K, N = 1627, 5376, 21504
UUID = 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'


def emit(kind, **fields):
    print(json.dumps({'type': kind, **fields}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--seconds', type=float, default=12)
    args = parser.parse_args()
    assert 0 < args.seconds <= 14
    buffer_bytes = (N * K + 2 * T * K + 2 * T * N) * 2
    forward_reference, vjp_reference = K / 8192, N / 524288
    if args.self_test:
        assert buffer_bytes < 1024**3 and forward_reference == .65625 and vjp_reference == .041015625
        emit('self_test', status='PASS', gpu_calls=0, buffer_bytes=buffer_bytes,
             forward_reference=forward_reference, input_vjp_reference=vjp_reference)
        return
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == UUID
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = torch.full((T, K), 1 / 64, device='cuda', dtype=torch.bfloat16)
    weight = torch.full((N, K), 1 / 128, device='cuda', dtype=torch.bfloat16)
    upstream = torch.full((T, N), 1 / 4096, device='cuda', dtype=torch.bfloat16)
    output, gradient = torch.empty_like(upstream), torch.empty_like(inputs)

    def projection():
        torch.mm(inputs, weight.t(), out=output)
        torch.mm(upstream, weight, out=gradient)

    def check_outputs():
        assert output.eq(forward_reference).all().item()
        assert gradient.eq(vjp_reference).all().item()

    for _ in range(4):
        projection()
    torch.cuda.synchronize()
    check_outputs()
    emit('workload_ready', pid=os.getpid(), shape={'T': T, 'K': K, 'N': N},
         dtype='BF16', buffer_bytes=buffer_bytes, allocator_cap_bytes=1024**3,
         torch_version=torch.__version__, cuda_runtime=torch.version.cuda,
         scope='Synthetic constant represented BF16 gate dimensions; repeated forward GEMM and dense input VJP. No checkpoint, LoRA, NCCL, training speed or training quality claim.')
    assert sys.stdin.readline().strip() == 'go'
    emit('workload_released', monotonic_ns=time.monotonic_ns(), realtime_ns=time.time_ns())
    time.sleep(1)
    start = time.monotonic_ns()
    emit('active_start', monotonic_ns=start, realtime_ns=time.time_ns())
    iterations = 0
    while time.monotonic_ns() < start + int(args.seconds * 1e9):
        projection()
        torch.cuda.synchronize()
        iterations += 1
    stop = time.monotonic_ns()
    emit('active_end', monotonic_ns=stop, realtime_ns=time.time_ns(), iterations=iterations)
    time.sleep(1)
    check_outputs()
    emit('workload_done', start_monotonic_ns=start, end_monotonic_ns=stop,
         iterations=iterations, output_input_vjp_exact_power_of_two_reference=True,
         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         peak_reserved_bytes=torch.cuda.max_memory_reserved(), payload_is_dram_traffic=False,
         whole_update_dram_gb_s=None, six_gpu_training_dram_gb_s=None)


if __name__ == '__main__':
    main()
