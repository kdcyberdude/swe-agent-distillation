"""Frozen two attention arms on5090s, every genuine episode2 postsummary action."""
import argparse
from pathlib import Path
from types import FunctionType, ModuleType

import long32k_summary_attention_two_arm_world3_replay_v1 as frozen
import long32k_summary_replay_binding_v2 as binding

ROOT, LAB = frozen.ROOT, frozen.LAB
IDENT = 'LONG32KSUMMARYATTENTIONPAIRWORLD35090V2'
UNIT = 'grpo-lab-long32ksummaryattentionpairworld35090v2.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29778
_identities = frozen.controls.identities
EXPECTED_GPUS = tuple(_identities.EXPECTED_GPUS[index] for index in (0, 1, 5))
assert_rank_gpu_identity = FunctionType(_identities.assert_rank_gpu_identity.__code__,
    {**_identities.__dict__, 'EXPECTED_GPUS': EXPECTED_GPUS})
verify_rank_gpu = FunctionType(_identities.verify_rank_gpu.__code__,
    {**_identities.__dict__, 'EXPECTED_GPUS': EXPECTED_GPUS,
     'assert_rank_gpu_identity': assert_rank_gpu_identity})
controls = ModuleType('long32k_summary_5090_replay_controls')
controls.__dict__.update(frozen.controls.__dict__)
controls.EXPECTED_GPUS, controls.verify_rank_gpu = EXPECTED_GPUS, verify_rank_gpu
frozen.require(frozen.preflight.__code__.co_consts.count((2, 3, 4)) == 1
    and frozen.preflight.__code__.co_consts.count('Exact bounded three4090 resources required') == 1,
    'Frozen resource preflight constants changed')
_scope = {**frozen.__dict__, **globals()}
preflight = FunctionType(frozen.preflight.__code__.replace(co_consts=tuple(
    (0, 1, 5) if value == (2, 3, 4) else
    'Exact bounded three5090 resources required' if value == 'Exact bounded three4090 resources required'
    else value for value in frozen.preflight.__code__.co_consts)), _scope)
_scope['preflight'] = preflight
run = FunctionType(frozen.run.__code__, _scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
