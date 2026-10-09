"""Append-only full-pair metadata routes; original operation and state checks."""
import inspect
from pathlib import Path

import sft31_packed_gpu_retention_readout_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '115baace53160ad745fffca45143160df1d06b2685ad4c5d574d061ed4e1cf54'
ORIGINAL_BINDING = prior.expected_binding
ORIGINAL_MAIN = prior.main
BINDING_ROUTES = (
    ("+ '_v2'", "+ ('_v2' if operation else '_v3')", 1),
    ("stem+'preparation-v1.json'", "stem+('preparation-v1.json' if operation else 'preparation-v2.json')", 1),
    ("stem+'admitted-plan-v2.json'", "stem+('admitted-plan-v2.json' if operation else 'admitted-plan-v3.json')", 1),
    ("'manifest-v2.json' if operation else arm+'-manifest-v2.json'", "'manifest-v2.json' if operation else arm+'-manifest-v3.json'", 1),
)
MAIN_ROUTES = (
    ("stem+'admitted-plan-v2.json'", "stem+('admitted-plan-v3.json' if args.phase == 'sft' else 'admitted-plan-v2.json')", 1),
    ("stem+'preparation-v1.json'", "stem+('preparation-v2.json' if args.phase == 'sft' else 'preparation-v1.json')", 3),
)


def routed(function, routes, namespace):
    source = inspect.getsource(function)
    changed = source
    for before, after, count in routes:
        prior.require(changed.count(before) == count and after not in changed, 'Counted metadata route')
        changed = changed.replace(before, after)
    restored = changed
    for before, after, count in reversed(routes):
        prior.require(restored.count(after) == count, 'Counted inverse metadata route')
        restored = restored.replace(after, before)
    prior.require(restored == source, 'Only declared metadata routes may change')
    exec(compile(changed, __file__ + ':original-reader-metadata-routes', 'exec'), namespace)
    return namespace[function.__name__]


def prepared():
    prior.require(prior.sha(SOURCE) == SOURCE_SHA, 'Original packed-retention reader changed')
    namespace = vars(prior)
    prior.expected_binding = routed(ORIGINAL_BINDING, BINDING_ROUTES, namespace)
    prior.main = routed(ORIGINAL_MAIN, MAIN_ROUTES, namespace)
    prior.__file__ = str(Path(__file__).resolve())
    return prior


if __name__ == '__main__':
    prepared().main()
