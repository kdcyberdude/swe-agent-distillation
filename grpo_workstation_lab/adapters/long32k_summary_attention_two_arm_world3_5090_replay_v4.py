"""Episode3 projected-source binding; frozen5090 loader and two attention arms."""
import argparse
from pathlib import Path
from types import FunctionType

import long32k_summary_attention_two_arm_world3_5090_replay_v3 as previous
import long32k_summary_replay_binding_v3 as binding

ROOT, LAB = previous.ROOT, previous.LAB
IDENT = 'LONG32KSUMMARYATTENTIONPAIRWORLD35090V4'
UNIT = 'grpo-lab-long32ksummaryattentionpairworld35090v4.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29778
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
