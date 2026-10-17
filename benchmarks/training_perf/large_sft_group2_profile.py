"""Bounded CUDA-event phase profile of the unchanged group2 SFT worker.

Event spans include host launch gaps on the current stream. Nested categories
overlap and must not be added together. These instrumented runs cannot qualify
a sustained MFU milestone.
"""
from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path
import time
from types import FunctionType, MethodType

try:
    from . import large_sft_group2_noflush_run as parent
except ImportError:
    import large_sft_group2_noflush_run as parent

group2 = parent.parent.parent.parent
base = group2.base


class Timings:
    def __init__(self, torch, weights):
        self.torch, self.weights = torch, weights
        self.events = []

    def wrap(self, function, label):
        def measured(*args, **kwargs):
            with self.region(label):
                return function(*args, **kwargs)
        return measured

    @contextmanager
    def region(self, label):
        assert len(self.events) < 100000, 'Bounded per-update event count'
        begin = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)
        stage = self.weights.cursor.stage
        begin.record()
        started = time.perf_counter()
        try:
            yield
        finally:
            end.record()
            self.events.append((label, stage, begin, end, time.perf_counter()-started))

    def read(self):
        self.torch.cuda.synchronize()
        rows = defaultdict(lambda: dict(calls=0, stream_seconds=0., host_seconds=0.))
        for label, stage, begin, end, host in self.events:
            row = rows[(label, stage)]
            row['calls'] += 1
            row['stream_seconds'] += begin.elapsed_time(end)/1000
            row['host_seconds'] += host
        return [dict(label=label, stage=stage, **row) for (label, stage), row in
                sorted(rows.items(),key=lambda item:(item[0][0],str(item[0][1])))]


@contextmanager
def profile_scope(policy, weights, output):
    owner = weights.backend.owner
    timer = Timings(owner.torch, weights)
    restores = []
    def replace(obj, name, function):
        original = getattr(obj, name)
        replacement = timer.wrap(original, function)
        setattr(obj, name, replacement)
        restores.append((obj, name, original, replacement))
    replace(owner.native, '_native_forward', 'frozen_forward_including_reuse')
    replace(owner, 'decode_weight', 'decode_weight')
    for index, layer in enumerate(policy.text_model.layers):
        kind = 'global' if index % 6 == 5 else 'local'
        replace(layer.self_attn, 'forward', kind+'/attention_module')
        replace(layer.mlp, 'forward', 'mlp_module')
    original_vjp = weights.vjp
    @contextmanager
    def vjp(_weights, layer):
        with timer.region('frozen_input_vjp'), original_vjp(layer):
            yield
    replacement_vjp = MethodType(vjp, weights)
    weights.vjp = replacement_vjp
    try:
        yield
    finally:
        assert weights.vjp is replacement_vjp
        weights.vjp = original_vjp
        for obj, name, original, replacement in reversed(restores):
            assert getattr(obj, name) is replacement
            setattr(obj, name, original)
        rank = int(os.environ['LOCAL_RANK'])
        prior = sorted(output.glob(f'rank{rank}.phase*.json'))
        base.write(output/f'rank{rank}.phase{len(prior)}.json', dict(
            schema='large_sft_group2_phase_profile_v1', instrumented=True,
            MFU_qualification=False, overlapping_categories=True,
            event_count=len(timer.events), operations=timer.read()))


def saved_provider(indices):
    provider = parent.saved_provider(indices)
    original = provider.binding
    @contextmanager
    def binding(policy, weights, *, enabled=False):
        with original(policy, weights, enabled=enabled) as stats:
            output = Path(os.environ['LARGE_SFT_PHASE_OUTPUT'])
            with profile_scope(policy, weights, output):
                yield stats
    provider.binding = binding
    return provider


def make_run(*args):
    function = FunctionType(parent.make_run.__code__,
        {**vars(parent), 'saved_provider': saved_provider}, 'make_run')
    return function(*args)


def rank_main(plan, output):
    os.environ['LARGE_SFT_PHASE_OUTPUT'] = str(output)
    function = FunctionType(parent.rank_main.__code__,
        {**vars(parent), 'make_run': make_run}, 'rank_main')
    return function(plan, output)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['mode'] == 'pilot' and plan['updates'] == 1
    return plan


if __name__ == '__main__':
    main = FunctionType(group2.main.__code__, {**vars(group2),
        'rank_main': rank_main, 'validate_plan': validate_plan, '__file__': __file__}, 'main')
    main()
