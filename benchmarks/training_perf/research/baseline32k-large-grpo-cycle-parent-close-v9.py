"""Finish the earned CPU handoff; retain the already closed audit producer8."""
import argparse
import inspect
import os
import resource
import signal
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-parent-close-v8')
source = inspect.getsource(prior.remaining)
before = "link(namespace['original'].__file__)"
after = 'link(handoff.prior.original.__file__)'
assert source.count(before) == 1
rewritten = source.replace(before, after)
assert rewritten.replace(after, before) == source
namespace = dict(vars(prior), __file__=__file__)
exec(compile(rewritten, __file__ + ':original_remaining_descriptor', 'exec'), namespace)
remaining = namespace['remaining']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
        signal.alarm(1200)
        began = prior.time.monotonic()
        print(prior.json.dumps(dict(result=remaining(),
            wall_seconds=prior.time.monotonic()-began, GPU_framework_calls=0)))
