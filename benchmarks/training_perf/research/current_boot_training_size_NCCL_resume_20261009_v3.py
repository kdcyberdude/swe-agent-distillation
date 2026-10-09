"""Bounded current-boot collective control at retained training message sizes."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / 'grpo_workstation_lab/reports/p2p_driver_isolated_NCCL_control_worker_v1.py'
PREP = HERE / 'current-boot-training-size-NCCL-resume-20261009-preparation-v3.json'
AP = HERE / 'current-boot-training-size-NCCL-resume-20261009-admitted-plan-v3.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_calls":0}')
        return
    assert args.plan == AP and args.output
    prep, plan = (json.loads(path.read_text()) for path in (PREP, AP))
    assert prep['default_off'] and not prep['dispatch_admitted']
    assert not plan['default_off'] and plan['dispatch_admitted']
    assert set(plan) == set(prep) | {'root_source_admission'}
    assert all(plan[key] == value for key, value in prep.items()
               if key not in ('default_off', 'dispatch_admitted', 'source_sha256'))
    review = plan['root_source_admission']
    assert plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP),
                                     review['path']: review['sha256']}
    assert all(sha(path) == digest for path, digest in plan['source_sha256'].items())
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == plan['boot_id']
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['uuids']
    assert int(os.environ['WORLD_SIZE']) == 6
    assert len(os.sched_getaffinity(0)) == 12
    assert os.environ['NCCL_P2P_LEVEL'] == 'SYS'
    assert not any(key in os.environ for key in ('NCCL_PROTO', 'NCCL_ALGO', 'NCCL_P2P_DISABLE'))
    spec = importlib.util.spec_from_file_location('_original_NCCL_control', ORIGINAL)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.SIZES = tuple(plan['requested_global_buffer_bytes'])
    original.SPEC = {**original.SPEC, 'requested_global_buffer_bytes': list(original.SIZES),
                     'ROOT_external_lifetime_limit_seconds': 90,
                     'ROOT_external_host_memory_budget_GiB': 12,
                     'ROOT_external_CPU_limit': 12,
                     'ROOT_external_GPU_budget_GiB_each': 5,
                     'scope': plan['scope']}
    sys.argv = [str(ORIGINAL), '--execute', '--expected-uuids', ','.join(plan['uuids']),
                '--p2p-control', 'default']
    # Original BF16 nonzero rank patterns, seven checks, barriers and full
    # completion timings remain unchanged; only message sizes and envelope vary.
    original.main()


if __name__ == '__main__':
    main()
