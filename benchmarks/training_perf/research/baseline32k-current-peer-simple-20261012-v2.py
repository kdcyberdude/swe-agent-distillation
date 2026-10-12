"""Bounded current-boot official NVIDIA direct-peer correctness diagnostic."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
PAIRS = {'0-5': ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-1738707b-dfa6-96df-839a-a291d4272011'],
         '1-5': ['GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67', 'GPU-1738707b-dfa6-96df-839a-a291d4272011'],
         '3-4': ['GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7', 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c']}
BOOT = 'a5adb866-dc27-4b75-85d1-e51646ddc9ec'
BINARY = ROOT/'grpo_workstation_lab/reports/p2p_driver_isolated_offline_cuda13_samples_v1/bin/simpleP2P'
BINARY_SHA = '66d253809d5a80514be3c35ecdec2e6b522d20de758889cc05586814044820c0'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--pair', choices=PAIRS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0}')
        return 0
    assert args.pair in PAIRS
    UUIDS = PAIRS[args.pair]
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(UUIDS)
    assert len(os.sched_getaffinity(0)) == 1
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT
    assert hashlib.sha256(BINARY.read_bytes()).hexdigest() == BINARY_SHA
    args.output.mkdir(exist_ok=False)
    start = time.monotonic()
    result = subprocess.run([str(BINARY)], capture_output=True, timeout=45)
    assert len(result.stdout)+len(result.stderr) < 4*2**20
    (args.output/'sample.log').write_bytes(result.stdout+result.stderr)
    text = result.stdout.decode()
    passed = result.returncode == 0 and 'Test passed' in text
    record = dict(passed=passed, exit_code=result.returncode,
        seconds=time.monotonic()-start, finished_UTC=datetime.now(timezone.utc).isoformat(),
        boot_id=BOOT, physical_GPUs=list(map(int, args.pair.split('-'))), UUIDs=UUIDS,
        CPU_affinity=sorted(os.sched_getaffinity(0)), binary_sha256=BINARY_SHA,
        scope='Official simpleP2P: enabled bidirectional peer copies and remote-memory kernel correctness. Initial H2D pattern and final D2H verification are diagnostic input/audit only; no training relay.',
        payload_bandwidth_scope='Synthetic alternating64MiB copies using sample CUDA-event interval; printed GB/s is GiB/s arithmetic. Not training bandwidth or a physical ceiling.',
        training_qualification=False, MFU=None, measured_training_PCIe_bandwidth=None)
    (args.output/'receipt.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
