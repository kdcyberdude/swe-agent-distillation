"""Default-off original small SDPA/frozen-MLP native600 observer binding."""
import argparse
import inspect
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

origin = __import__('baseline32k-small-sft-pm-worker-v3')
query = __import__('baseline32k-large-SFT600-observer-query600-binding-v1')
common = __import__('baseline32k-large-SFT600-observer-full600-worker-v1')
HERE, ROOT = origin.HERE, origin.ROOT
ENTRY = Path(__file__).resolve()
PREP = HERE/'baseline32k-small-SFT600-observer-query600-PREP-v1.json'
AP = HERE/'baseline32k-small-SFT600-observer-query600-admitted-v1.json'
NATIVE = HERE/'baseline32k-native-sft-loop-v1.py'
STAGE = 'full600'
OBSERVER = dict(common.OBSERVER, query_policy=query.POLICY,
    event_cap=query.POLICY['event_cap'], record_cap=query.POLICY['record_cap'],
    event_completion_method='actual_NOT_READY_before_SUCCESS_after',
    useful_units='Actual initial Linear flags plus attention estimate; complete original loss.backward',
    fine_shared_KV_VJP_timing='unknown', loaded_all6_qualification=False)
require, read, write, sha = origin.require, origin.read, origin.write, origin.sha

guard_namespace = dict(vars(origin.guard), ENTRY=ENTRY, PREP=PREP, AP=AP)
for name, value in vars(origin.guard).items():
    if isinstance(value, FunctionType) and value.__globals__ is vars(origin.guard):
        function = FunctionType(value.__code__, guard_namespace, name, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__; guard_namespace[name] = function
guard = SimpleNamespace(**guard_namespace)
namespace = dict(vars(origin), ENTRY=ENTRY, PREP=PREP, AP=AP, guard=guard)
admission = FunctionType(origin.admission.__code__, namespace, 'admission')
queue_sources = FunctionType(origin.queue_sources.__code__, namespace, 'queue_sources')


class Bridge(common.Bridge):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs); self.policy = None; self.phase = None

    def small_guard(self, args, rank, world, UUIDs):
        query.frozen.Observer.small_guard(self, args, rank, world, UUIDs)

    def install_small(self, torch, policy, phase):
        require(self.policy is None and self.inner is None, 'Original hook-install seam precedes native warmup')
        self.policy, self.phase = policy, phase

    def small_forward(self, tokens, config, head_dims):
        return common.capacity.nullcontext() if self.inner is None or self.inner.capture_disabled else self.inner.small_forward(tokens, config, head_dims)

    def small_backward(self):
        return common.capacity.nullcontext() if self.inner is None or self.inner.capture_disabled else self.inner.small_backward()


_source = inspect.getsource(common.capacity.Bridge.ingress)
_changed = _source
_edits = [
    ('self.prepared_work is not None', 'self.policy is not None and self.phase is not None', 1),
    ('self.inner.large_work = self.prepared_work; self.inner.set_update(1)',
     'self.inner.install_small(self.torch, self.policy, self.phase); self.inner.set_update(1)', 1)]
for _before, _after, _count in _edits:
    require(_changed.count(_before) == _count, 'Exact original common ingress seam')
    _changed = _changed.replace(_before, _after)
_inverse = _changed
for _before, _after, _count in reversed(_edits):_inverse = _inverse.replace(_after, _before)
require(_inverse == _source, 'Complete original common ingress source inverse')
_scope = dict(common.capacity.Bridge.ingress.__globals__,
    observer=SimpleNamespace(**dict(vars(query.frozen), Observer=query.Observer)), OBSERVER=OBSERVER)
exec(compile('class _SmallIngressOnly:\n'+_changed, str(ENTRY)+':common ingress', 'exec'), _scope)
Bridge.ingress = _scope['_SmallIngressOnly'].ingress
Bridge.ingress.sft600_source_inverse_verified = True


def bind_native(original, bridge):
    def extend_private(function, receiver, edits):
        return query.frozen.private(function, receiver, edits+[
            ('        if repetition == 1:\n            measured_loop_start = start\n',
             '        if repetition == 1:\n            measured_loop_start = start\n            _sft600.ingress(dist, dist.distributed_c10d._get_default_store(), start)\n', 1)])
    binder = FunctionType(query.frozen.bind_small_main.__code__,
        dict(query.frozen.bind_small_main.__globals__, private=extend_private), 'bind_small_main')
    binder.__kwdefaults__ = query.frozen.bind_small_main.__kwdefaults__
    return binder(original, bridge, enabled=True)


def run(plan, output):
    require(plan['observer'] == OBSERVER and plan['cost']['worker_seconds'] == 800
        and plan['cost']['controller_seconds'] == 830 and plan['timeout_seconds'] == 850,
        'Exact original small800/830 plus850 queue bound')
    bridge = Bridge(plan, output, int(os.environ['LOCAL_RANK']))
    def load(path, name):
        module = origin.load(path, name)
        if Path(path) == NATIVE:module.main = bind_native(module.main, bridge)
        return module
    original = FunctionType(origin.run.__code__, dict(namespace, load=load), 'run')
    try:return original(plan, output)
    except BaseException:
        bridge.close(failed=True); raise
    finally:
        if not bridge.closed:bridge.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:run(admission(args.plan), args.output)
    else:print(json.dumps(dict(default_off=True, GPU_calls=0, framework_imports=0, AP_or_dispatch=False)))
