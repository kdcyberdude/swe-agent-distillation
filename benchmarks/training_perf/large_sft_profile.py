"""Queued, single-rank profiler for one genuine post-warmup large SFT update.

Uses a private copy of the retained runner; live sources and arithmetic stay
unchanged. Profiled timing is diagnostic and cannot qualify an MFU milestone.
"""
import argparse
import ast
import inspect
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_run as base
except ImportError:
    import large_sft_run as base

SEAMS = [
    ("                with scheduler.scope(policy,torch,grouped_forward,state.function,runtime.transport,runtime.weights,enabled=True) as checkpoint:\n",
     "                _profile.start(locals())\n                with scheduler.scope(policy,torch,grouped_forward,state.function,runtime.transport,runtime.weights,enabled=True) as checkpoint:\n", 1),
    ("                began_sync = time.monotonic()\n",
     "                _profile.stop(locals())\n                began_sync = time.monotonic()\n", 1),
]


def validate_plan(plan):
    base.validate_plan(plan)
    assert plan['mode'] == 'pilot' and plan['updates'] == 1
    assert plan['attention'] == 'native_pack' and not plan.get('quality_fixture')
    assert plan['profile'] == dict(rank=2, update=1, record_shapes=True,
                                  profile_memory=False, with_stack=False)
    return plan


class Profile:
    def __init__(self, plan, output):
        self.plan, self.output, self.active = plan, output, None

    def start(self, namespace):
        selection = self.plan['profile']
        if namespace['rank'] != selection['rank'] or namespace['repetition'] != selection['update']:
            return
        torch = namespace['torch']
        assert self.active is None
        self.active = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=selection['record_shapes'], profile_memory=False, with_stack=False)
        self.active.__enter__()

    def stop(self, namespace):
        # Stop/export processing is CPU-heavy. All rank collectives and model
        # cleanup must finish before one rank starts that processing.
        return

    def finish(self):
        if self.active is None:
            return
        profiler, self.active = self.active, None
        profiler.__exit__(None, None, None)
        profiler.export_chrome_trace(str(self.output / 'rank2.profile.json'))
        averages = profiler.key_averages(group_by_input_shape=True)
        rows = [dict(name=e.key, count=e.count, shapes=e.input_shapes,
                     self_cpu_us=e.self_cpu_time_total, cpu_us=e.cpu_time_total,
                     self_device_us=e.self_device_time_total, device_us=e.device_time_total)
                for e in averages]
        base.write(self.output / 'rank2.profile-summary.json', dict(
            schema='large_sft_profile_v1', selection=self.plan['profile'],
            source_sha256=self.plan['source_sha256'],
            MFU_qualification=False, scope='Instrumented forward and backward; profiler overhead included',
            operations=sorted(rows, key=lambda r: r['self_device_us'], reverse=True)))


def render_factory(source):
    before = '            edits = edits + extra\n'
    after = '            edits = edits + extra + _profile_seams\n'
    assert source.count(before) == 1 and after not in source
    source = source.replace(before, after, 1)
    before = '                _capture_local_gradients=capture_local_gradients)\n'
    after = '                _capture_local_gradients=capture_local_gradients, _profile=_profile)\n'
    assert source.count(before) == 1 and after not in source
    source = source.replace(before, after, 1)
    ast.parse(source)
    return source


def provider_with_labels(provider):
    def create(torch, *, enabled=False):
        core = provider.create(torch, enabled=enabled)
        for name in ('forward', 'vjp'):
            original = getattr(core, name)
            def operation(*args, _original=original, _name=name):
                kind = 'global' if args[-1] is None else 'local'
                with torch.profiler.record_function('sft/attention/' + kind + '/' + _name):
                    return _original(*args)
            setattr(core, name, operation)
        return core
    return SimpleNamespace(**{**vars(provider), 'create': create})


def rank_main(plan, output):
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    rank = int(os.environ['LOCAL_RANK'])
    class Bridge(retained.Bridge):
        def close(self, *, failed=False):
            super().close(failed=failed)
            path = self.output / f'rank{self.rank}.SFT600-observer.json'
            value = base.read(path)
            value.update(stage='profile_pilot', attention=plan['attention'],
                         full600_stage_admitted=False, MFU_qualification=False)
            base.write(path, value)
    bridge = Bridge(plan, output, rank)
    profile = Profile(plan, output)
    namespace = {**base.__dict__, '_profile_seams': SEAMS, '_profile': profile}
    exec(compile(render_factory(inspect.getsource(base.make_rank_run)),
                 str(__file__) + ':factory', 'exec'), namespace)
    provider = base.load(base.HERE / 'large_sft_native_pack_attention.py', 'profile_attention')
    function = namespace['make_rank_run'](plan, bridge, provider_with_labels(provider))
    function(plan, output)
    profile.finish()


def controller(plan_path, output):
    function = FunctionType(base.controller.__code__,
        {**base.__dict__, 'validate_plan': validate_plan, 'ENTRY': Path(__file__).resolve()},
        'controller')
    function(plan_path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = validate_plan(base.read(args.plan))
    if args.rank:
        rank_main(plan, args.output)
    else:
        controller(args.plan.resolve(), args.output)


if __name__ == '__main__':
    main()
