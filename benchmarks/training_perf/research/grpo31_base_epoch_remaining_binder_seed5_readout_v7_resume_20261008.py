"""Strict original seed5 reader; exact known-launch retry worker metadata only."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_next_readout_v6_resume_20261008 as prior

PRIOR_SHA = 'b5006f36d049e8f7a7e8ed11ecd5a7f21c48416e53b6786c7d64ccdc30329926'
if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != PRIOR_SHA:
    raise ValueError('Frozen exact original manifest/source/arithmetic reader changed')


def prepared(index):
    if type(index) is not int or index != 5: raise ValueError('Only next original seed5 retry readout route')
    namespace = prior.prepared(index); prefix = 'grpo31-base-epoch-group-seed5-resume-20261008'
    namespace.update(__file__=str(Path(__file__).resolve()),
        JOB=namespace['ROOT'] / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed5_resume_20261008_v6',
        GPU_PLAN=namespace['HERE'] / (prefix + '-admitted-plan-v6.json'),
        GPU_PREP=namespace['HERE'] / (prefix + '-preparation-v5.json'),
        MANIFEST_PREP=namespace['HERE'] / (prefix + '-manifest-preparation-v5.json'),
        CPU_PREP=namespace['HERE'] / (prefix + '-readout-preparation-v7.json'),
        ADMITTED=namespace['HERE'] / (prefix + '-readout-admitted-plan-v8.json'))
    tree, _ = prior.prior.archive_tree(index); seam = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'grpo31_base_epoch_next_supervisor_v3_resume_20261008.py':
            node.value = 'grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008.py'; seam += 1
    if seam != 1: raise ValueError('Exactly one new original retry supervisor filename route')
    exec(compile(tree, __file__ + ':exact known-launch identity metadata', 'exec'), namespace)
    return namespace


def main():
    namespace = {**prior.main.__globals__, 'prepared': prepared, '__file__': __file__}
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
