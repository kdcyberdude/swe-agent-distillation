"""Source-only original first-update restore for explicit TRAIN epoch provenance."""
import argparse
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_remaining_binder_restore_resume_20261008 as prior
import grpo31_base_epoch_remaining_binder_TRAIN_learner_resume_20261008 as learning

PRIOR_SHA = '8ee435ef064d79e38e6d1fc35fb8e8015f08a3c8dfb94a82a9a08226dfc3fd16'
LEARNER_SHA = '11b3cf62fabd63c1e07505285035718a522e53f2724daeba84d6687ffc648720'


def prepared():
    for module, digest in ((prior, PRIOR_SHA), (learning, LEARNER_SHA)):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen original BASE restore or explicit TRAIN learner changed')
    old_namespace = prior.prepared()
    namespace = dict(old_namespace)
    namespace.update(__name__='_grpo31_TRAIN_stable_epoch_native_restore', __file__=str(Path(__file__).resolve()))
    for key, value in old_namespace.items():
        if isinstance(value, FunctionType) and value.__globals__ is old_namespace:
            bound = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__; namespace[key] = bound
    namespace['learner'] = namespace['prepared_learner'] = prior.learning.RuntimeView(learning.prepared())
    namespace['SOURCE_RECORD'] = learning.SOURCE_RECORD
    preflight, _, _ = prior.trees(old_namespace['_restore_tree'])
    routes = {
        'grpo31_BASE_epoch_native_restore_parent_v1': 'grpo31_TRAIN_stable_epoch_native_restore_parent_v1',
        'grpo31_BASE_epoch_native_value_admissions_v1': 'grpo31_TRAIN_stable_epoch_native_value_admissions_v1',
        'grpo31_BASE_epoch_native_value_source_review_v1': 'grpo31_TRAIN_stable_epoch_native_value_source_review_v1',
        prior.learning.KIND: learning.KIND}
    seams = {key: 0 for key in routes}
    for node in ast.walk(preflight):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in routes:
            seams[node.value] += 1; node.value = routes[node.value]
    if set(seams.values()) != {1}: raise ValueError('Exactly four explicit TRAIN restore provenance seams required')
    exec(compile(ast.fix_missing_locations(preflight), __file__, 'exec'), namespace)
    return namespace


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('{"status":"DEFAULT_OFF_SOURCE_ONLY","dispatch_ready":false,"GPU_calls":0,"framework_imports":0,"optimizer_steps":0}')


if __name__ == '__main__': main()
