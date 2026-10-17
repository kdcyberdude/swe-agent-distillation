"""Bounded six-GPU pinned-host payload rates for exact activation-offload admission.

Counts application bytes completed between events, not PCIe wire/counter bytes.
This synthetic diagnostic contains no useful training work or MFU claim.
"""
import argparse
import json
import os
from pathlib import Path
import time

PAYLOAD_BYTES = 256 * 2**20
COPIES = 32
SAMPLES = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 6 or any(not x.startswith('GPU-') for x in visible):
        raise ValueError('All six queue-owned GPU UUIDs required')
    import torch
    import torch.distributed as dist
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(2 * 2**30 / torch.cuda.get_device_properties(rank).total_memory)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    if dist.get_world_size() != 6 or dist.get_rank() != rank:
        raise ValueError('One process per physical training GPU required')
    args.output.mkdir(parents=True, exist_ok=True)
    source = torch.empty(PAYLOAD_BYTES, dtype=torch.uint8, pin_memory=True)
    destination = torch.empty_like(source, pin_memory=True)
    source.view(-1, 256).copy_(torch.arange(256, dtype=torch.int16).to(torch.uint8))
    destination.fill_(255)
    device = torch.empty(PAYLOAD_BYTES, dtype=torch.uint8, device=rank)
    device.copy_(source, non_blocking=True)
    destination.copy_(device, non_blocking=True)
    torch.cuda.synchronize()
    if not torch.equal(source, destination):
        raise RuntimeError('Warmup full-byte roundtrip failed')
    rows = []
    try:
        for direction in ['H2D', 'D2H']:
            for sample in range(SAMPLES):
                torch.cuda.synchronize()
                dist.barrier(device_ids=[rank])
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                cpu_begin = time.monotonic_ns()
                begin.record()
                for _ in range(COPIES):
                    if direction == 'H2D':
                        device.copy_(source, non_blocking=True)
                    else:
                        destination.copy_(device, non_blocking=True)
                end.record()
                end.synchronize()
                cpu_end = time.monotonic_ns()
                seconds = begin.elapsed_time(end) / 1000
                # Keep byte checks and untimed reverse copies outside every
                # rank's measured phase, including ranks that finish later.
                dist.barrier(device_ids=[rank])
                # Validate the H2D result through an untimed full D2H copy.
                if direction == 'H2D':
                    destination.copy_(device, non_blocking=True)
                    torch.cuda.synchronize()
                exact = torch.equal(source, destination)
                rows.append(dict(direction=direction, sample=sample, payload_bytes=PAYLOAD_BYTES * COPIES,
                                 copies_completed=COPIES, event_seconds=seconds,
                                 cpu_begin_monotonic_ns=cpu_begin, cpu_end_monotonic_ns=cpu_end,
                                 application_payload_GB_s=PAYLOAD_BYTES * COPIES / seconds / 1e9,
                                 full_roundtrip_byte_exact=exact))
                (args.output / f'rank{rank}.json').write_text(json.dumps(dict(
                    rank=rank, GPU_UUID=visible[rank], torch=torch.__version__, rows=rows,
                    pinned_host_bytes=2 * PAYLOAD_BYTES, device_buffer_bytes=PAYLOAD_BYTES), indent=2) + '\n')
                if not exact:
                    raise RuntimeError('Full-byte copy integrity failed')
        all_rows = [None] * 6 if rank == 0 else None
        dist.gather_object(rows, all_rows, dst=0)
        if rank == 0:
            phases = []
            for index in range(2 * SAMPLES):
                selected = [items[index] for items in all_rows]
                common_begin = min(x['cpu_begin_monotonic_ns'] for x in selected)
                common_end = max(x['cpu_end_monotonic_ns'] for x in selected)
                phases.append(dict(direction=selected[0]['direction'], sample=selected[0]['sample'],
                    global_application_payload_bytes=sum(x['payload_bytes'] for x in selected),
                    CPU_enclosure_seconds=(common_end - common_begin) / 1e9,
                    aggregate_enclosed_payload_GB_s=sum(x['payload_bytes'] for x in selected) / (common_end - common_begin),
                    launch_skew_seconds=(max(x['cpu_begin_monotonic_ns'] for x in selected) - common_begin) / 1e9,
                    per_rank_application_payload_GB_s=[x['application_payload_GB_s'] for x in selected]))
            report = dict(scope=__doc__, all_byte_checks_passed=True,
                          payload_bytes_per_copy=PAYLOAD_BYTES, copies_per_phase=COPIES,
                          phases=phases, rows=all_rows,
                          limits='Pinned synthetic copy only. No concurrent training/MLP, activation lifetime, six-GPU offload overlap, energy or MFU proof; PCIe protocol bytes not measured.')
            (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps(dict(all_byte_checks_passed=True, phases=phases)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
