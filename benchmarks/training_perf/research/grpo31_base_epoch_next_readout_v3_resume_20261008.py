"""Unchanged strict next reader, routed to the appended execute CLI packet."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_next_readout_v2_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '4731735231fc8837a075eae8cbdac28c873ff8deae6fb8fd777862a6b16568ef'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen root-qualified next reader changed')


def prepared(index):
    namespace = prior.prepared(index)
    prefix = prior.prior.supervisor.names(index)
    namespace.update(
        __file__=str(Path(__file__).resolve()),
        JOB=prior.prior.HERE.parents[2] / ('benchmarks/results/training_perf/gpu_queue/jobs/'
            + 'grpo31_BASE_epoch_seed' + str(index) + '_resume_20261008_v3'),
        GPU_PLAN=prior.prior.HERE / (prefix + '-admitted-plan-v3.json'),
        GPU_PREP=prior.prior.HERE / (prefix + '-preparation-v2.json'),
        MANIFEST_PREP=prior.prior.HERE / (prefix + '-manifest-preparation-v2.json'),
        CPU_PREP=prior.prior.HERE / (prefix + '-readout-preparation-v3.json'),
        ADMITTED=prior.prior.HERE / (prefix + '-readout-admitted-plan-v4.json'))
    source_tree, _, _ = prior.prior.tree(index)
    source_tree = prior.qualified.correct_archive(source_tree)
    archive = ast.Module(body=[node for node in source_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == 'archive_gate'], type_ignores=[])
    seams = 0
    for node in ast.walk(archive):
        if isinstance(node, ast.Constant) and node.value == 'grpo31_base_epoch_next_supervisor_resume_20261008.py':
            node.value = 'grpo31_base_epoch_next_supervisor_v2_resume_20261008.py'; seams += 1
    if seams != 1:
        raise ValueError('Exact appended worker filename route required')
    # Recompilation also binds the original jobpath default to the new JOB.
    exec(compile(ast.fix_missing_locations(archive), __file__ + ':worker route', 'exec'), namespace)
    return namespace


def main():
    namespace = {**prior.main.__globals__, 'prepared': prepared, '__file__': __file__}
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__,
                            prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__':
    main()
