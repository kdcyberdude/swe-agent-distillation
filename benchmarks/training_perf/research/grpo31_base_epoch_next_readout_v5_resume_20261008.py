"""Exact completed seed2-v4 manifest flags; future jobs retain original held flags."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_next_readout_v4_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = 'c0c12e7ed537cde27ac8b43c6db6d911e07ba33b2a5d3a8464ead80b487f28f2'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen complete-namespace strict reader changed')


def archive_tree(index):
    tree, _, _ = prior.prior.prior.prior.tree(index)
    tree = prior.prior.prior.qualified.correct_archive(tree)
    tree = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
        and node.name == 'archive_gate'], type_ignores=[])
    seams = dict(worker=0, actual_dispatch=0, actual_default=0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'grpo31_base_epoch_next_supervisor_resume_20261008.py':
            node.value = 'grpo31_base_epoch_next_supervisor_v3_resume_20261008.py'; seams['worker'] += 1
        if index == 2 and isinstance(node, ast.Compare):
            if ast.unparse(node) == "job['dispatch_admitted'] is False":
                node.comparators[0].value = True; seams['actual_dispatch'] += 1
            if ast.unparse(node) == "job['default_off'] is True":
                node.comparators[0].value = False; seams['actual_default'] += 1
    if seams != dict(worker=1, actual_dispatch=int(index == 2), actual_default=int(index == 2)):
        raise ValueError('Exact completed seed2 manifest flag boundaries changed')
    return ast.fix_missing_locations(tree), seams


def prepared(index):
    namespace = prior.prepared(index)
    prefix = prior.prior.prior.prior.supervisor.names(index)
    namespace.update(__file__=str(Path(__file__).resolve()),
        CPU_PREP=prior.prior.prior.prior.HERE / (prefix + '-readout-preparation-v5.json'),
        ADMITTED=prior.prior.prior.prior.HERE / (prefix + '-readout-admitted-plan-v6.json'))
    tree, _ = archive_tree(index)
    exec(compile(tree, __file__ + ':exact completed manifest flags', 'exec'), namespace)
    return namespace


def main():
    namespace = {**prior.main.__globals__, 'prepared': prepared, '__file__': __file__}
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
