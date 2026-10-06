"""Future ROOT-owned synthetic collective control; default is CPU description."""
import argparse
import datetime
import json
import os
import statistics
import time


OWNED_UUIDS = {
    'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
    'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445',
    'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c',
    'GPU-1738707b-dfa6-96df-839a-a291d4272011',
}
SIZES = (4, 65536, 4194304, 67108864)
SPEC = {
    'kind': 'p2p_driver_isolated_NCCL_control_worker_v1',
    'scope': 'synthetic BF16 NCCL controls; no model or training qualification',
    'collectives': ['all_reduce', 'all_gather_into_tensor', 'reduce_scatter_tensor'],
    'requested_global_buffer_bytes': list(SIZES),
    'warmups_each_case': 2,
    'timed_repetitions_each_case': 5,
    'default_CPU_only': True,
    'ROOT_external_lifetime_limit_seconds': 60,
    'ROOT_external_GPU_budget_GiB_each': 2,
    'ROOT_external_host_memory_budget_GiB': 8,
    'ROOT_external_CPU_limit': 4,
    'project_elapsed_speedup_claim': False,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-uuids')
    parser.add_argument('--p2p-control', choices=('default', 'disabled'))
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(SPEC, sort_keys=True))
        return
    uuids = (args.expected_uuids or '').split(',')
    if (len(uuids) not in (2, 6) or len(set(uuids)) != len(uuids)
            or not set(uuids) <= OWNED_UUIDS
            or os.environ.get('CUDA_VISIBLE_DEVICES') != args.expected_uuids
            or int(os.environ.get('WORLD_SIZE', '0')) != len(uuids)):
        raise ValueError('Exact ROOT-selected owned UUIDs and world size required')
    control = os.environ.get('NCCL_P2P_DISABLE')
    if not ((args.p2p_control == 'default' and control is None)
            or (args.p2p_control == 'disabled' and control == '1')):
        raise ValueError('NCCL control must match the explicit requested arm')

    import torch
    import torch.distributed as dist

    begin = time.monotonic()
    local_rank = int(os.environ['LOCAL_RANK'])
    if not 0 <= local_rank < len(uuids):
        raise ValueError('Local rank outside owned UUID list')
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=30))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', local_rank)
    startup = time.monotonic() - begin
    rows = []
    try:
        expected_sum = world * (world + 1) // 2
        for requested_bytes in SIZES:
            shard = max(1, requested_bytes // (2 * world))
            total = shard * world
            for operation in SPEC['collectives']:
                if operation == 'all_reduce':
                    source = torch.empty(total, dtype=torch.bfloat16, device=device)
                    output = source
                elif operation == 'all_gather_into_tensor':
                    source = torch.empty(shard, dtype=torch.bfloat16, device=device)
                    output = torch.empty(total, dtype=torch.bfloat16, device=device)
                else:
                    source = torch.empty(total, dtype=torch.bfloat16, device=device)
                    output = torch.empty(shard, dtype=torch.bfloat16, device=device)
                timings = []
                for repetition in range(7):
                    source.fill_(rank + 1)
                    dist.barrier()
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    if operation == 'all_reduce':
                        dist.all_reduce(source)
                    elif operation == 'all_gather_into_tensor':
                        dist.all_gather_into_tensor(output, source)
                    else:
                        dist.reduce_scatter_tensor(output, source)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - started
                    if repetition >= 2:
                        timings.append(elapsed)
                    if operation == 'all_gather_into_tensor':
                        correct = all(bool((output[i * shard:(i + 1) * shard] == i + 1).all().item())
                                      for i in range(world))
                    else:
                        correct = bool((output == expected_sum).all().item())
                    if not correct:
                        raise RuntimeError(f'Collective data mismatch: rank{rank}, {operation}, {requested_bytes}')
                rows.append({'operation': operation, 'requested_global_buffer_bytes': requested_bytes,
                             'actual_global_buffer_bytes': total * 2,
                             'source_bytes_each_rank': source.numel() * 2,
                             'timings_seconds': timings, 'median_seconds': statistics.median(timings),
                             'integer_exact_BF16_pattern_passes': 7})
                del source, output
        gathered = [None] * world
        dist.all_gather_object(gathered, {'rank': rank, 'uuid': uuids[local_rank],
                                        'startup_seconds': startup, 'rows': rows,
                                        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                        'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()})
        if rank == 0:
            print(json.dumps({**SPEC, 'default_CPU_only': False, 'status': 'synthetic_control_pass',
                              'p2p_control': args.p2p_control, 'torch_version': torch.__version__,
                              'torch_cuda_version': torch.version.cuda,
                              'nccl_version': list(torch.cuda.nccl.version()),
                              'CUDA_VISIBLE_DEVICES': args.expected_uuids,
                              'NCCL_environment': {k: v for k, v in os.environ.items() if k.startswith('NCCL_')},
                              'per_rank': gathered, 'total_worker_wall_seconds': time.monotonic() - begin}),
                  flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
