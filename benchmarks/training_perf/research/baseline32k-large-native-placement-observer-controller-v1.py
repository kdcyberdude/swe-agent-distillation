"""Default-off unique receipt for an observer-only native placement correction."""
import argparse
import hashlib
from pathlib import Path
import sys
import types

FOREIGN = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/rl32k_baseline_audit_20261012')
SUPPORT_SHA = 'be09131d691d6bfcc6eb45dda0f585c41bee0543ff1da6a1000ecaadb88a2728'
LABEL = 'rl32k-longbench-large-placement-pilot-v1'


def run(output, admission):
    path = FOREIGN/'keeper_controller_support_v2.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SUPPORT_SHA
    sys.path.insert(0, str(FOREIGN))
    from keeper_controller_support_v2 import execute
    assert execute.__code__.co_freevars == ()
    original_label = execute.__globals__['label']

    def label(size, mode):
        assert size == 'large' and mode == 'pilot'
        return LABEL

    private_globals = dict(execute.__globals__, label=label)
    private = types.FunctionType(execute.__code__, private_globals, execute.__name__, execute.__defaults__, execute.__closure__)
    assert execute.__globals__['label'] is original_label and private.__code__ is execute.__code__
    return private('large', output, admission)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--admission', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None and args.admission is not None
        raise SystemExit(run(args.output, args.admission))
    print('{"default_off":true,"GPU_Docker_calls":0}')
