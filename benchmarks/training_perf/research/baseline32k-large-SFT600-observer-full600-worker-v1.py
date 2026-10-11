"""Held native600 SFT trajectory with the frozen scalar timing observer."""
import os
from pathlib import Path
from types import FunctionType
capacity = __import__('baseline32k-large-SFT600-observer-worker-v1')
HERE, ROOT, native, observer = capacity.HERE, capacity.ROOT, capacity.native, capacity.observer
ENTRY = Path(__file__).resolve()
PREP = HERE / 'baseline32k-large-SFT600-observer-full600-PREP-v1.json'
AP = HERE / 'baseline32k-large-SFT600-observer-full600-admitted-v1.json'
STAGE = 'full600'
OBSERVER = dict(capacity.OBSERVER, stage=STAGE, conditional_on_actual_capacity_pass=True,
                original_native_stop=True, uncovered_common_interval='unknown_not_shifted')
require, read, write, sha = native.require, native.read, native.write, native.sha


def validate_plan(prep, plan):
    require(prep['observer'] == plan['observer'] == OBSERVER
            and plan['operation']['optimizer_steps'] is None
            and plan['operation']['minimum_training_seconds'] == 600
            and plan['cost']['worker_seconds'] == 1600 and plan['cost']['controller_seconds'] == 1660
            and prep['timeout_seconds'] == plan['timeout_seconds'] == 1700,
            'Held native600 observer stage and original1600/1660/1700 limits')
    return native.validate_plan(prep, plan)


class Bridge(capacity.Bridge):
    def close(self, *, failed=False):
        if self.closed:
            return
        self.closed = True; self.failed = self.failed or failed
        if self.inner is not None:
            self.inner.close(failed=failed)
            receipt = self.inner.receipt()
        else:
            receipt = dict(records=[], capture_complete=False, observed_end_ns=None, run_failed=self.failed)
        receipt.update(stage=STAGE, ingress=self.ingress_record, native_measured_updates=self.update,
            source_inverse_verified=True, full600_native_stopping_preserved_in_source=True,
            full600_stage_admitted=True, capacity_screen_completed=False, overhead_qualified=False,
            scope='Actual shared rank0 ingress clock plus600 wall seconds; native stop unchanged. Uncovered commonEnd stays unknown.')
        self.sink(self.output / f'rank{self.rank}.SFT600-observer.json', receipt)


namespace = dict(vars(native), ENTRY=ENTRY, PREP=PREP, AP=AP, validate_plan=validate_plan)
for name in ('admission', 'queue_sources', 'rank_leases'):
    function = getattr(native, name)
    namespace[name] = FunctionType(function.__code__, namespace, name, function.__defaults__, function.__closure__)
admission, queue_sources, rank_leases = (namespace[name] for name in ('admission', 'queue_sources', 'rank_leases'))
original_run = FunctionType(native.run.__code__, namespace, 'run', native.run.__defaults__, native.run.__closure__)


def run(plan, output):
    bridge = Bridge(plan, output, int(os.environ['LOCAL_RANK']))
    return capacity.bind_run(original_run, bridge, stage=STAGE)(plan, output)


namespace['run'] = run
main = FunctionType(native.main.__code__, namespace, 'main', native.main.__defaults__, native.main.__closure__)
if __name__ == '__main__':
    main()
