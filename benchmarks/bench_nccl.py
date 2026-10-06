"""Measure host-mediated NCCL all-reduce on a selected GPU group."""

from __future__ import annotations

import json
import os
import statistics
import time

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
import torch.distributed as dist


def main() -> None:
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    results = []
    for size_mib in (8, 64, 256):
        tensor = torch.ones(size_mib * 1024 * 1024 // 4,
                            dtype=torch.float32, device="cuda")
        for _ in range(3):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        dist.barrier()
        samples = []
        for _ in range(10):
            dist.barrier()
            start = time.perf_counter()
            dist.all_reduce(tensor)
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, samples)
        if rank == 0:
            slowest = [max(device_samples[index] for device_samples in gathered)
                       for index in range(len(samples))]
            results.append({"size_mib": size_mib,
                            "median_seconds": round(statistics.median(slowest), 4),
                            "effective_gib_per_second": round(
                                size_mib / 1024 / statistics.median(slowest), 2)})
        del tensor
    if rank == 0:
        print(json.dumps({"visible_gpus": os.environ["CUDA_VISIBLE_DEVICES"],
                          "world_size": dist.get_world_size(), "results": results}))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
