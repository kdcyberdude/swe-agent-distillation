"""Independent six-card VRAM copy reference; no model or training payloads."""
import argparse
import json
import os
from pathlib import Path
import time

UUIDS = ('c919cc4d-df44-8633-7870-f4f1ac6b21e4', '5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'ef79a5da-b848-4f9d-0757-fef2c475b445', '7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    '7cd4029c-4d25-a4fb-f511-553261bcb77c', '1738707b-dfa6-96df-839a-a291d4272011')
N, REPEATS, TRIALS = 512 * 2**20, 64, 10


def create(path, value):
    with path.open('x') as handle: json.dump(value, handle, indent=2, sort_keys=True)


def rank_probe(rank, output):
    import torch
    torch.cuda.set_device(rank)
    properties = torch.cuda.get_device_properties(rank)
    assert str(properties.uuid).lower().removeprefix('gpu-') == UUIDS[rank]
    source = torch.ones(N, dtype=torch.uint8, device=rank)
    target = torch.empty_like(source)
    assert source.data_ptr() != target.data_ptr()
    for _ in range(4): target.copy_(source)
    torch.cuda.synchronize(rank)
    create(output / f'ready-{rank}.json', {'rank': rank, 'time_ns': time.time_ns()})
    deadline = time.monotonic() + 60
    while not (output / 'START.json').is_file():
        assert time.monotonic() < deadline
        time.sleep(.01)
    elapsed = []
    for _ in range(TRIALS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(REPEATS): target.copy_(source)
        end.record(); end.synchronize(); elapsed.append(start.elapsed_time(end) / 1000)
    assert torch.equal(source, target)
    peak = torch.cuda.max_memory_reserved(rank)
    assert peak <= 4 * 2**30
    create(output / f'rank{rank}.json', {'kind': 'actual_VRAM_copy_rank_reference_v1', 'status': 'pass',
        'physical_index': rank, 'GPU_uuid': 'GPU-' + UUIDS[rank], 'name': properties.name,
        'buffer_bytes': N, 'copies_per_trial': REPEATS, 'trials_seconds': elapsed,
        'copy_payload_GB_per_second': [N * REPEATS / seconds / 1e9 for seconds in elapsed],
        'logical_read_plus_write_GB_per_second': [2 * N * REPEATS / seconds / 1e9 for seconds in elapsed],
        'actual_DRAM_byte_counter_measured': False, 'copy_output_exact': True,
        'torch_peak_reserved_device_bytes': peak, 'attained_reference_not_absolute_ceiling': True})


def execute(output):
    assert os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,2,3,4,5'
    assert output.name == 'measurements' and output.parent.name == 'HARDWAREVRAMCOPY6V1'
    output.mkdir()
    import torch.multiprocessing as mp
    workers = mp.spawn(rank_probe, args=(output,), nprocs=6, join=False)
    deadline = time.monotonic() + 60
    while not all((output / f'ready-{rank}.json').is_file() for rank in range(6)):
        assert time.monotonic() < deadline
        time.sleep(.01)
    create(output / 'START.json', {'time_ns': time.time_ns(), 'all_six_ready': True})
    while not workers.join(timeout=1): pass
    assert all(json.loads((output / f'rank{rank}.json').read_text())['status'] == 'pass' for rank in range(6))
    create(output / 'result.json', {'kind': 'hardware_VRAM_copy_six_complete_v1', 'status': 'pass',
        'ranks': list(range(6)), 'model_payload_reads': 0, 'GPU6_touched': False,
        'attained_reference_not_absolute_ceiling': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.execute:
        assert args.output is not None
        execute(args.output)
    else: print(json.dumps({'status': 'CPU_dry_no_actions', 'GPU_runtime_actions': 0}))
