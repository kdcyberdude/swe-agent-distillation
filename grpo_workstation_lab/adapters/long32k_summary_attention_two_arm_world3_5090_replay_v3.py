"""Replay2 plus private5090 offload-loader scope; identical initialization/math."""
import argparse
from pathlib import Path
from types import FunctionType, ModuleType

import long32k_summary_attention_two_arm_world3_5090_replay_v2 as previous

ROOT, LAB = previous.ROOT, previous.LAB
IDENT = 'LONG32KSUMMARYATTENTIONPAIRWORLD35090V3'
UNIT = 'grpo-lab-long32ksummaryattentionpairworld35090v3.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29778
_original_loader = previous.controls.loader
previous.frozen.require(_original_loader.require_loader_scope.__code__.co_consts.count('2,3,4') == 1,
    'Frozen loader GPU scope changed')
loader = ModuleType('long32k_summary_private_world3_5090_loader')
loader.__dict__.update(_original_loader.__dict__)
loader.require_loader_scope = FunctionType(_original_loader.require_loader_scope.__code__.replace(co_consts=tuple(
    '0,1,5' if value == '2,3,4' else value.replace('three4090', 'three5090')
    if isinstance(value, str) else value for value in _original_loader.require_loader_scope.__code__.co_consts)),
    loader.__dict__)
loader.init_policy = FunctionType(_original_loader.init_policy.__code__, loader.__dict__)
controls = ModuleType('long32k_summary_private_5090_complete_controls')
controls.__dict__.update(previous.controls.__dict__)
controls.loader = loader
_scope = {**previous._scope, **globals()}
preflight = FunctionType(previous.preflight.__code__, _scope)
_scope['preflight'] = preflight
run = FunctionType(previous.run.__code__, _scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
