"""Measure pinned host transfer bandwidth for the two 4090 PCIe slots."""

from __future__ import annotations

import json
import os
import statistics
import time

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch


def measure(gpu: int, size_mib: int = 512) -> dict:
    cpu = torch.empty(size_mib * 1024 * 1024, dtype=torch.uint8,
                      pin_memory=True)
    device = torch.empty_like(cpu, device=f"cuda:{gpu}")
    timings = {}
    for direction in ("host_to_gpu", "gpu_to_host"):
        source, destination = ((cpu, device) if direction == "host_to_gpu"
                               else (device, cpu))
        for _ in range(3):
            destination.copy_(source, non_blocking=True)
        torch.cuda.synchronize(gpu)
        samples = []
        for _ in range(10):
            start = time.perf_counter()
            destination.copy_(source, non_blocking=True)
            torch.cuda.synchronize(gpu)
            samples.append(time.perf_counter() - start)
        timings[direction + "_gib_per_second"] = round(
            size_mib / 1024 / statistics.median(samples), 2)
    return {"gpu": gpu, "name": torch.cuda.get_device_name(gpu), **timings}


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Unset CUDA_VISIBLE_DEVICES to measure physical GPUs 4 and 6")
    print(json.dumps([measure(4), measure(6)]))
