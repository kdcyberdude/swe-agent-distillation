"""Default-off composition of the frozen pointer products and compact backward.

Both arms execute the qualified pointer QK/dP entry. Only the compact arm adds
the original frozen compact backward; the original SFT worker executes once.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=('selected', 'compact'), required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0,
                          'arm': args.arm, 'automatic_promotion': False}))
        return
    if not plan['dispatch_admitted']:
        raise ValueError('Composition requires root admission')
    for path, digest in plan['source_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Frozen composition source changed: ' + path)
    compact = load(plan['compact_wrapper'], '_e2b_compact_pointer_compact')
    pointer = load(plan['pointer_wrapper'], '_e2b_compact_pointer_pointer')
    original_load = compact.load
    calls = 0

    def run_pointer():
        nonlocal calls
        calls += 1
        if calls != 1:
            raise ValueError('Original SFT must be delegated exactly once')
        sys.argv = [plan['pointer_wrapper'], '--plan', str(args.plan), '--output',
                    str(args.output), '--arm', 'pointer', '--run']
        pointer.main()

    def dispatch(path, name):
        if str(path) == plan['sft_worker']:
            return SimpleNamespace(main=run_pointer)
        return original_load(path, name)

    compact.load = dispatch
    sys.argv = [plan['compact_wrapper'], '--plan', str(args.plan), '--output',
                str(args.output), '--arm', args.arm, '--run']
    completed = False
    try:
        compact.main()
        if calls != 1:
            raise ValueError('The delegated original SFT did not execute')
        completed = True
    finally:
        compact.load = original_load
        args.output.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ['LOCAL_RANK'])
        witness = {'schema': 'e2b_compact_pointer_composition_runtime_v1',
                   'rank': rank, 'arm': args.arm, 'completed': completed,
                   'plan_sha256': sha(args.plan), 'entry_source_sha256': sha(__file__),
                   'original_SFT_delegations': calls, 'original_SFT_source_forks': 0,
                   'pointer_products_enabled_in_both_arms': True,
                   'compact_backward_enabled': args.arm == 'compact',
                   'automatic_promotion': False}
        (args.output / f'compact-pointer-runtime-rank{rank}.json').write_text(
            json.dumps(witness, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
