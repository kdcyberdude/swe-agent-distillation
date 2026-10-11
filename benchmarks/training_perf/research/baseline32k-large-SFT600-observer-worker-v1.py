"""Default-off append-only large native SFT observer capacity screen.

The first stage is original reset warmup plus one real measured Adam update.
It does not certify600s. Root alone reviews/adopts/dispatches the held PREP.
Imports are standard-library/source-only; the original worker imports Torch.
"""
from contextlib import nullcontext
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import time
from types import FunctionType

HERE = Path(__file__).resolve().parent
ENTRY = Path(__file__).resolve()
PREP = HERE / 'baseline32k-large-SFT600-observer-PREP-v1.json'
AP = HERE / 'baseline32k-large-SFT600-observer-admitted-v1.json'
NATIVE_PATH = HERE / 'baseline32k-large-sft-sustained-worker-v1.py'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


native = load(NATIVE_PATH, 'private_original_large_SFT600_worker')
observer = load(HERE / 'baseline32k-SFT600-observer-v1.py', 'private_frozen_SFT600_observer')
require, read, write, sha, ROOT = native.require, native.read, native.write, native.sha, native.ROOT
STAGE = 'capacity_one_measured_update'
OBSERVER = dict(stage=STAGE, window_seconds=600, common_clock='rank0_host_PrefixStore_after_original_measured_start',
    preregistered_clock=False, host_ingress_timeout_seconds=10, event_cap=1024, record_cap=4096,
    replay_useful_flops=0, tensor_views=False, additional_CUDA_fences=0,
    overhead_qualified=False, numerical_qualified=False, ten_minute_qualified=False)


def validate_plan(prep, plan):
    require(prep['observer'] == plan['observer'] == OBSERVER and plan['operation']['optimizer_steps'] == 1
            and plan['operation']['minimum_training_seconds'] == 0,
            'Exact one-update diagnostic observer stage; no600qualification')
    require(plan['cost']['worker_seconds'] == 580 and plan['cost']['controller_seconds'] == 590
            and prep['timeout_seconds'] == plan['timeout_seconds'] == 600,
            'Exact bounded all6 capacity-screen budget')
    # Reverse only the separately declared diagnostic stopping fields for the
    # unchanged original source/operation/resource admission guard.
    original_prep, original_plan = dict(prep), dict(plan)
    for value in (original_prep, original_plan):
        value['operation'] = dict(value['operation'], optimizer_steps=None, minimum_training_seconds=600)
    native.validate_plan(original_prep, original_plan)
    return plan


def finished(rank, repetition, stop, loop_start, stage):
    require(stage in (STAGE, 'full600'), 'Explicit observer source stage')
    if stage == STAGE:
        return rank == 0 and repetition == 1
    return rank == 0 and repetition >= 2 and stop['monotonic_seconds'] - loop_start['monotonic_seconds'] >= 600


def complete(loop_start, loop_stop, repetition, stage):
    if stage == STAGE:
        return bool(loop_start and loop_stop and repetition == 1)
    require(stage == 'full600', 'Explicit observer source stage')
    return bool(loop_start and loop_stop and loop_stop['monotonic_seconds'] - loop_start['monotonic_seconds'] >= 600)


class Bridge:
    """Delay observer construction until the real post-warmup common-clock seam."""
    def __init__(self, plan, output, rank, *, sink=write, monotonic_ns=time.monotonic_ns, utc_ns=time.time_ns):
        self.plan, self.output, self.rank, self.sink = plan, Path(output), rank, sink
        self.monotonic_ns, self.utc_ns = monotonic_ns, utc_ns
        self.torch = None; self.inner = None; self.prepared_work = None
        self.update = 0; self.ingress_record = None; self.closed = False; self.failed = False

    def attach(self, torch):
        require(self.torch is None or self.torch is torch, 'Original already-imported framework identity')
        self.torch = torch

    def validate_rank(self, rank, world, UUIDs):
        require(rank == self.rank and world == 6 and UUIDs == self.plan['GPU_UUIDs'], 'Actual all6 observer/native UUID join')

    def set_update(self, update):
        self.update = update
        if self.inner is not None:
            self.inner.set_update(update)

    def configure_large(self, policy, owner, tokens, targets, original_report):
        work, head = observer.large_split(policy, owner, tokens, targets)
        require(sum(sum(row) for row in work.values()) + 2 * head ==
                original_report['useful_model_training_flops_estimate'], 'Original retained useful-work estimate conserved')
        self.prepared_work = work  # Scalar metadata only; no extra policy/tensor lifetime.

    def ingress(self, dist, store, start):
        require(self.inner is None and self.update == 1 and self.torch is not None
                and self.prepared_work is not None, 'One actual post-warmup measured-start ingress')
        attempt = self.plan['root_admission']['attempt_id']
        channel = dist.PrefixStore('SFT600observer/' + attempt + '/', store)
        began = self.monotonic_ns()
        if self.rank == 0:
            common = dict(attempt_id=attempt, common_start_ns=self.monotonic_ns(),
                common_start_UTC_ns=self.utc_ns(), window_seconds=600, GPU_UUIDs=self.plan['GPU_UUIDs'])
            channel.set('clock', json.dumps(common, separators=(',', ':')))
        channel.wait(['clock'], timedelta(seconds=10))
        raw = channel.get('clock')
        require(len(raw) <= 4096, 'Bounded common host clock witness')
        common = json.loads(raw)
        require(set(common) == {'attempt_id', 'common_start_ns', 'common_start_UTC_ns', 'window_seconds', 'GPU_UUIDs'}
                and common['attempt_id'] == attempt and common['window_seconds'] == 600
                and common['GPU_UUIDs'] == self.plan['GPU_UUIDs']
                and type(common['common_start_ns']) is int and common['common_start_ns'] > 0
                and type(common['common_start_UTC_ns']) is int and common['common_start_UTC_ns'] > 0,
                'Exact actual rank0 common600 host clock')
        witness = dict(rank=self.rank, gpu_UUID=self.plan['GPU_UUIDs'][self.rank],
            common_start_ns=common['common_start_ns'])
        channel.set(f'rank{self.rank}', json.dumps(witness, separators=(',', ':')))
        keys = [f'rank{rank}' for rank in range(6)]
        channel.wait(keys, timedelta(seconds=10))
        for rank, key in enumerate(keys):
            payload = channel.get(key)
            require(len(payload) <= 4096 and json.loads(payload) == dict(rank=rank,
                    gpu_UUID=self.plan['GPU_UUIDs'][rank], common_start_ns=common['common_start_ns']),
                    'All6 acknowledge the same actual clock before measured objective')
        ended = self.monotonic_ns()
        require(ended >= common['common_start_ns'], 'Same-host monotonic clock ingress')
        self.inner = observer.Observer(self.torch, rank=self.rank, gpu_UUIDs=self.plan['GPU_UUIDs'],
            common_start_ns=common['common_start_ns'], enabled=True,
            event_cap=OBSERVER['event_cap'], record_cap=OBSERVER['record_cap'])
        self.inner.large_work = self.prepared_work; self.inner.set_update(1)
        self.ingress_record = dict(**common, local_original_energy_start_seconds=start['monotonic_seconds'],
            local_ingress_started_ns=began, local_ingress_completed_ns=ended,
            local_ingress_wait_ns=ended-began, common_scope_ingress_overhead_ns=ended-common['common_start_ns'],
            scope='Actual rep1 post-release/original barrier/device-fence/energy snapshot; host waits included in common600')

    def group(self, start, phase):
        return nullcontext() if self.inner is None else self.inner.group(start, phase)

    def head_checkpoint(self, checkpoint, function, preceding, targets, head, *, use_reentrant):
        if self.inner is None:
            return checkpoint(function, preceding, targets, use_reentrant=use_reentrant)
        return self.inner.head_checkpoint(checkpoint, function, preceding, targets, head, use_reentrant=use_reentrant)

    def synchronize(self, original):
        return original() if self.inner is None else self.inner.synchronize(original)

    def close(self, *, failed=False):
        if self.closed:
            return
        self.closed = True; self.failed = self.failed or failed
        if self.inner is not None:
            self.inner.close(failed=failed)
            receipt = self.inner.receipt()
        else:
            receipt = dict(records=[], capture_complete=False, observed_end_ns=None, run_failed=self.failed)
        receipt.update(stage=STAGE, ingress=self.ingress_record, capacity_screen_completed=not failed and self.update == 1,
            source_inverse_verified=True, full600_native_stopping_preserved_in_source=True,
            full600_stage_admitted=False, overhead_qualified=False)
        self.sink(self.output / f'rank{self.rank}.SFT600-observer.json', receipt)


def bind_run(original, bridge, *, stage=STAGE):
    require(stage in (STAGE, 'full600'), 'Explicit source-only stage binding')
    edits = [
        ('                if repetition == 1:\n                    loop_start = start\n',
         '                if repetition == 1:\n                    loop_start = start\n                    _sft600.ingress(dist, store, start)\n', 1),
        ("rank==0 and repetition>=2 and stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600",
         "_observer_finished(rank, repetition, stop, loop_start, _observer_stage)", 1),
        ("loop_start and loop_stop and loop_stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600,'600 productive seconds'",
         "_observer_complete(loop_start, loop_stop, repetition, _observer_stage),'Declared observer diagnostic/native duration'", 1),
    ]
    def extend_private(function, receiver, changes, *, globals_override=None):
        extra = edits if function is original else []
        namespace = dict(globals_override or {}, _observer_finished=finished,
                         _observer_complete=complete, _observer_stage=stage)
        return observer.private(function, receiver, changes + extra, globals_override=namespace)
    # Private function globals only: no mutation of the frozen observer module.
    namespace = dict(observer.bind_large_run.__globals__, private=extend_private)
    binder = FunctionType(observer.bind_large_run.__code__, namespace, observer.bind_large_run.__name__,
                          observer.bind_large_run.__defaults__, observer.bind_large_run.__closure__)
    binder.__kwdefaults__ = observer.bind_large_run.__kwdefaults__
    return binder(original, bridge, enabled=True)


namespace = dict(vars(native), ENTRY=ENTRY, PREP=PREP, AP=AP, validate_plan=validate_plan)
for name in ('admission', 'queue_sources', 'rank_leases'):
    function = getattr(native, name)
    namespace[name] = FunctionType(function.__code__, namespace, name, function.__defaults__, function.__closure__)
admission, queue_sources, rank_leases = (namespace[name] for name in ('admission', 'queue_sources', 'rank_leases'))
original_run = FunctionType(native.run.__code__, namespace, 'run', native.run.__defaults__, native.run.__closure__)


def run(plan, output):
    bridge = Bridge(plan, output, int(os.environ['LOCAL_RANK']))
    return bind_run(original_run, bridge)(plan, output)


namespace['run'] = run
main = FunctionType(native.main.__code__, namespace, 'main', native.main.__defaults__, native.main.__closure__)
if __name__ == '__main__':
    main()
