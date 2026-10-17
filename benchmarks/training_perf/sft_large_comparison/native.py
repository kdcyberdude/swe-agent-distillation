"""900-second wrapper around the existing opt-in QAT SFT worker.

Only duration/collector bounds and measurement metadata change. Imported source,
the six documents, initializer, model, objective and optimization stay pinned.
"""
import argparse
import inspect
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import large_sft_qkv_global as optimized
import large_sft_run as base

ORIGINAL_VALIDATE = base.validate_plan


def validate(plan):
    if plan['minimum_seconds'] != (900 if plan['mode'] == 'sustained' else 0):
        raise ValueError('This cohort requires 900 post-warmup seconds')
    if not 0 < plan['cost']['worker_seconds'] < plan['cost']['controller_seconds'] <= 2100:
        raise ValueError('Bounded whole-worker duration required')
    reverse = {**plan, 'minimum_seconds': 600 if plan['mode'] == 'sustained' else 0,
               'cost': {**plan['cost'], 'worker_seconds': 1200, 'controller_seconds': 1240}}
    ORIGINAL_VALIDATE(reverse)
    return plan


def bridge900():
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    original = retained.Bridge
    namespace = dict(original.ingress.__globals__)
    parent_observer = namespace['observer'].Observer
    class Observer(parent_observer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.common_end_ns = self.common_start_ns + 900_000_000_000
    namespace['observer'] = SimpleNamespace(**{**vars(namespace['observer']), 'Observer': Observer})
    source = textwrap.dedent(inspect.getsource(original.ingress))
    for before, after in [('window_seconds=600', 'window_seconds=900'),
                          ("common['window_seconds'] == 600", "common['window_seconds'] == 900")]:
        assert source.count(before) == 1
        source = source.replace(before, after, 1)
    exec(compile(source, str(__file__)+':ingress900', 'exec'), namespace)
    class Bridge(original):
        ingress = namespace['ingress']
        def close(self, *, failed=False):
            super().close(failed=failed)
            path = self.output / f'rank{self.rank}.SFT600-observer.json'
            value = base.read(path)
            value.update(measurement_cohort='sft_large_comparison_20261015', window_seconds=900)
            base.write(path, value)
    retained.Bridge = Bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = validate(base.read(args.plan))
    base.validate_plan = validate
    if args.rank:
        bridge900()
        optimized.rank_main(plan, args.output)
    else:
        # Sampling starts after reset warmup. Its own bound must stay <=1280s,
        # independently of the inclusive model-loading/controller deadline.
        source = inspect.getsource(base.controller)
        before = 'str(plan["cost"]["controller_seconds"]), str(capture)'
        assert source.count(before) == 1
        source = source.replace(before, '"1280", str(capture)', 1)
        namespace = {**vars(base), 'validate_plan': validate, 'ENTRY': Path(__file__).resolve()}
        exec(compile(source, str(__file__)+':controller', 'exec'), namespace)
        namespace['controller'](args.plan.absolute(), args.output)


if __name__ == '__main__':
    main()
