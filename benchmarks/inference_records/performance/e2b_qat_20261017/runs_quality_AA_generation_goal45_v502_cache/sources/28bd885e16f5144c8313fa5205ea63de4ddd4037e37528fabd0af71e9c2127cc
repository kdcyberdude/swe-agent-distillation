"""GPU board energy: cumulative NVML counters or bounded historical power integration."""
from __future__ import annotations

import csv
from datetime import datetime
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo


def counter_delta(before, after):
    if before is None or after is None or after < before:
        return None
    return (after - before) / 1000  # NVML reports millijoules.


class BoardEnergy:
    def __init__(self, uuids):
        import pynvml
        self.nv = pynvml
        self.nv.nvmlInit()
        self.handles = {u: self.nv.nvmlDeviceGetHandleByUUID(u) for u in uuids}

    def snapshot(self):
        counters = {}
        for uuid, handle in self.handles.items():
            try:
                counters[uuid] = self.nv.nvmlDeviceGetTotalEnergyConsumption(handle)
            except self.nv.NVMLError:
                counters[uuid] = None
        return {"monotonic_seconds": time.perf_counter(), "millijoules": counters}

    def interval(self, before, after):
        joules = {u: counter_delta(before["millijoules"][u], after["millijoules"][u])
                  for u in self.handles}
        seconds = after["monotonic_seconds"] - before["monotonic_seconds"]
        total = sum(joules.values()) if all(v is not None for v in joules.values()) else None
        return {"method": "NVML cumulative GPU board energy", "seconds": seconds,
                "per_gpu_joules": joules, "joules": total,
                "mean_gpu_board_watts": total / seconds if total is not None and seconds > 0 else None,
                "scope": "selected GPU boards, includes idle/waiting; excludes CPU, RAM and PSU losses"}


def integrate_samples(samples, start, end, max_gap=2.0):
    """Clip trapezoids to the exact interval; never extrapolate or bridge large gaps."""
    if end <= start:
        raise ValueError("Energy window must have positive duration")
    samples = sorted({float(t): float(p) for t, p in samples
                      if math.isfinite(t) and math.isfinite(p) and p >= 0}.items())
    joules = covered = 0.0
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        a, b = max(start, t0), min(end, t1)
        if b <= a or t1 - t0 > max_gap:
            continue
        pa = p0 + (p1 - p0) * (a - t0) / (t1 - t0)
        pb = p0 + (p1 - p0) * (b - t0) / (t1 - t0)
        joules += (pa + pb) * (b - a) / 2
        covered += b - a
    return {"covered_joules": joules, "coverage_fraction": covered / (end - start),
            "covered_seconds": covered,
            "joules": joules if covered >= (end - start) * .999 else None}


def historical_energy(path: Path, start, end, uuids, timezone="Asia/Kolkata"):
    samples = {u: [] for u in uuids}
    with path.open() as file:
        for raw in csv.DictReader(file):
            row = {k.strip(): v.strip() for k, v in raw.items() if k and v}
            uuid = row.get("uuid")
            if uuid not in samples:
                continue
            try:
                timestamp = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
                timestamp = timestamp.replace(tzinfo=ZoneInfo(timezone)).timestamp()
                power = float(row["power.draw [W]"].split()[0])
            except (KeyError, ValueError):
                continue
            samples[uuid].append((timestamp, power))
    per_gpu = {u: integrate_samples(s, start, end) for u, s in samples.items()}
    valid = all(r["joules"] is not None for r in per_gpu.values())
    total = sum(r["joules"] for r in per_gpu.values()) if valid else None
    return {"method": "estimate: trapezoidal integration of sampled GPU board power",
            "start_utc_seconds": start, "end_utc_seconds": end, "seconds": end - start,
            "source_timezone": timezone, "max_gap_seconds": 2.0, "per_gpu": per_gpu,
            "joules": total, "mean_gpu_board_watts": total / (end - start) if valid else None,
            "scope": "selected six GPU boards during setup/update/export; excludes restore and whole-system power"}
