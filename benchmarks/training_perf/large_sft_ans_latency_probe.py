"""Same exact ANS packet screen with declared larger chunks and latency mode.

The default64KiB/concurrency configuration failed both size and time gates.
These two bounded configurations test model/header overhead and GPU scheduling;
the original correctness, compact-storage and timing thresholds remain fixed.
"""
import inspect
from types import FunctionType

try:
    from . import large_sft_ans_probe as parent
except ImportError:
    import large_sft_ans_probe as parent


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_chunk_bytes'] in (262144, 1048576)
    assert plan['ANS_execution_policy'] == 'LATENCY'
    return plan


def source():
    original = inspect.getsource(parent.run)
    before = "nvcomp.Codec(algorithm='ANS', data_type='<f2', device_id=card, cuda_stream=stream)"
    after = before[:-1]+", uncomp_chunk_size=plan['ANS_chunk_bytes'], execution_policy=nvcomp.ExecutionPolicy.LATENCY)"
    assert original.count(before) == 2
    changed = original.replace(before, after)
    anchor = "nvcomp_CUDA_version=nvcomp.__cuda_version__,"
    replacement = anchor+" ANS_chunk_bytes=plan['ANS_chunk_bytes'], ANS_execution_policy=plan['ANS_execution_policy'],"
    assert changed.count(anchor) == 1
    changed = changed.replace(anchor, replacement, 1)
    assert changed.replace(replacement, anchor, 1).replace(after, before) == original
    return changed


scope = {**parent.run.__globals__, '__file__':__file__, '__doc__':__doc__}
exec(compile(source(), __file__+':same_screen_declared_ANS_configuration', 'exec'), scope)
run = scope['run']
original = parent.main
main = FunctionType(original.__code__, {**original.__globals__, 'validate':validate, 'run':run,
    '__file__':__file__, '__doc__':__doc__}, original.__name__, original.__defaults__, original.__closure__)


if __name__ == '__main__':
    main()
