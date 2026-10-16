"""Default-off closed-only CPU reader; original operation and counter gates."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys

HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path, cap=4*2**20):
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= cap, 'Missing/oversized closed metadata: '+str(path))
    return json.loads(path.read_text())


def metric(value):
    return {name: value[name] for name in ('useful_FLOPs_lower', 'useful_FLOPs_upper',
        'MFU_pct', 'MFU_lower_pct', 'MFU_upper_pct')}


def counter_windows(directory, gpu, UUID, start):
    # Reuse the original frozen five-column/final-drain/all-anchor gates.
    import pm_pcie_calibration_readout_v1 as five
    import small_sft20_pm_strict as strict
    path = directory/'capture.jsonl'
    require(path.stat().st_size <= 128*2**20, 'Bounded retained PM metadata')
    with path.open() as file:
        records = [json.loads(line) for line in file if line.strip()]
    samples = five.validate_raw_five(records)
    strict.capture_integrity(five.projected_dram(records))
    alignment = strict.clock_alignment(records)
    target = next(row for row in records if row['type'] == 'target')
    require(target['physical_index'] == gpu and target['uuid'] == UUID and target['period_ns'] == 10_000_000,
        'Actual original rank/UUID/10ms PM identity')
    require(sha(directory/'counter-image-before-final.bin') == sha(directory/'counter-image.bin'),
        'Actual stopped PM image unchanged')
    low, high = alignment['offset_min_cpu_minus_monotonic_ns'], alignment['offset_max_cpu_minus_monotonic_ns']
    samples = samples[1:]  # Original whole guard0 is excluded, never recovered.
    require(samples and all(b['start_cpu_ns'] >= a['end_cpu_ns'] for a, b in zip(samples, samples[1:])),
        'Actual ordered nonoverlapping samples')
    continuous = all(b['start_cpu_ns'] == a['end_cpu_ns'] for a, b in zip(samples, samples[1:]))
    windows = []
    peaks = [1792 if gpu in (0, 1, 5) else 1008, 31.50769230769231, 31.50769230769231]
    for index in range(11):
        a = start if index == 10 else start+index*60_000_000_000
        b = start+600_000_000_000 if index == 10 else a+60_000_000_000
        contained = [row for row in samples if row['start_cpu_ns']-high >= a and row['end_cpu_ns']-low <= b]
        intersecting = [row for row in samples if row['end_cpu_ns']-low > a and row['start_cpu_ns']-high < b]
        complete = continuous and samples[0]['start_cpu_ns']-low <= a and samples[-1]['end_cpu_ns']-high >= b
        lower = [math.fsum(row['metric_values_bytes'][k] for row in contained) for k in (2, 3, 4)]
        upper = [math.fsum(row['metric_values_bytes'][k] for row in intersecting) for k in (2, 3, 4)] if complete else None
        windows.append(dict(index=None if index == 10 else index, seconds=(b-a)/1e9,
            contained_samples=len(contained), straddling_or_uncertain_samples=len(intersecting)-len(contained),
            certainly_contained_sample_seconds=sum(row['end_cpu_ns']-row['start_cpu_ns'] for row in contained)/1e9,
            full_window_counter_coverage=complete, DRAM_PCIe_read_write_bytes_lower=lower,
            DRAM_PCIe_read_write_bytes_upper=upper,
            DRAM_PCIe_read_write_GB_s_lower=[count/(b-a) for count in lower],
            DRAM_PCIe_read_write_GB_s_upper=None if upper is None else [count/(b-a) for count in upper],
            DRAM_PCIe_read_write_reference_pct_lower=[100*count/(b-a)/peak for count, peak in zip(lower, peaks)],
            DRAM_PCIe_read_write_reference_pct_upper=None if upper is None else [100*count/(b-a)/peak for count, peak in zip(upper, peaks)]))
    alignment = {key: value for key, value in alignment.items() if key != 'anchor_offset_bounds_ns'}
    return dict(gpu=gpu, UUID=UUID, integrity_passed=True, windows=windows, clock_alignment=alignment,
        reference_GB_s=peaks,
        clock_model='Original all-anchor constant CUPTI CPU-minus-host offset envelope; unobserved clock jumps remain unexcluded.',
        scope='Actual device-wide complete samples, including graphics. No bytes/time interpolation, idle subtraction, cable routing or wire throughput claim.',
        capture_sha256=sha(path))

