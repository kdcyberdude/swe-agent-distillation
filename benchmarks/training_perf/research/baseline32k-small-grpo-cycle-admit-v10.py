"""Fresh metadata only: retained TRAIN46 implementation9 and original gates."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
from types import FunctionType

prior = __import__('baseline32k-small-grpo-cycle-admit-v9')
HERE, PREFIX = prior.HERE, prior.PREFIX


def write(name, value):
    path = HERE / (PREFIX + name + '-v10.json')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return prior.prior.ref(path)


def routed(value):
    if not isinstance(value, str):
        return value
    # Only metadata/queue identity changes; actual child implementation stays9.
    return value.replace('-v9.json', '-v10.json').replace('fullcycle-v9', 'fullcycle-v10')


admit = FunctionType(prior.admit.__code__.replace(co_consts=tuple(
    routed(value) for value in prior.admit.__code__.co_consts)),
    dict(prior.admit.__globals__, write=write), prior.admit.__name__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if not parser.parse_args().admit:
        print('{"default_off":true,"authority_issued":false,"GPU_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
        signal.alarm(60)
        # Root calls only after all-six dispatch is ready, then enqueues at once.
        admit()
