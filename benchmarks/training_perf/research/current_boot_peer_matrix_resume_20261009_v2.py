"""Bounded current-boot CUDA sample wrapper for the lease-aware Python queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'benchmarks/gpu_setup'))
from run import UUIDS

p = argparse.ArgumentParser()
p.add_argument('--mode', choices=('read', 'write'), required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(UUIDS)
assert len(os.sched_getaffinity(0)) == 1
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == '9a03dbbf-668b-48a4-aabd-472479101c80'
a.output.mkdir()
binary = ROOT / 'grpo_workstation_lab/reports/p2p_driver_isolated_offline_cuda13_samples_v1/bin/p2pBandwidthLatencyTest'
command = [str(binary), '--numElems=16777216']
if a.mode == 'read':
    command.append('--p2p_read')
began = time.monotonic()
with (a.output / 'sample.log').open('x') as stream:
    completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=40)
(a.output / 'sample-receipt.json').write_text(json.dumps({
    'command': command, 'exit_code': completed.returncode,
    'seconds': time.monotonic() - began, 'mode': a.mode,
    'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'],
    'CPU_affinity': sorted(os.sched_getaffinity(0)),
    'scope': 'Synthetic zero-data CUDA sample copy timings; no data correctness, training or physical-limit qualification.',
}, indent=2) + '\n')
raise SystemExit(completed.returncode)
