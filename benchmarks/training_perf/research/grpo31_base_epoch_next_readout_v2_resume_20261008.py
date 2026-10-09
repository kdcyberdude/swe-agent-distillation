"""Exact held-manifest repair and actual-index affinity over frozen next reader."""
import ast
import copy
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_next_readout_resume_20261008 as prior
import grpo31_base_epoch_group_readout_v2_resume_20261008 as qualified

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '041c65f02e9342d751777fc1e012b55c822743a3dbd596386d2d733a45c1aba8'
QUALIFIED = Path(qualified.__file__).resolve()
QUALIFIED_SHA = 'f9e38ffeb7648ba5b25553399d30080ca33a068a39e739618533e3b27e2522f6'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen next reader1 source changed')
if hashlib.sha256(QUALIFIED.read_bytes()).hexdigest() != QUALIFIED_SHA:
    raise ValueError('Frozen root-admitted seed1 manifest/affinity repair changed')


def affinity_tree(index):
    prior.supervisor.names(index)
    tree = copy.deepcopy(qualified._affinity_tree)
    seams = {'bounded': 0, 'requested': 0, 'manifest': 0}
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in ('bounded_attempt_index', 'requested_attempt_index') and isinstance(node.value, ast.Constant) and node.value.value == 1:
            node.value.value = index; seams['bounded' if node.arg == 'bounded_attempt_index' else 'requested'] += 1
        if isinstance(node, ast.Compare) and ast.unparse(node) == "manifest['bounded_attempt_index'] != 1":
            node.comparators[0].value = index; seams['manifest'] += 1
    if set(seams.values()) != {1}:
        raise ValueError('Exact three actual original index affinity seams changed')
    return ast.fix_missing_locations(tree), seams


def prepared(index):
    namespace = prior.prepared(index)
    tree, _, _ = prior.tree(index)
    tree = qualified.correct_archive(tree)
    prefix = prior.supervisor.names(index)
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == prefix + '-readout-preparation-v1.json':
            node.value = prefix + '-readout-preparation-v2.json'; count += 1
    if count != 1:
        raise ValueError('Exact append-only CPU preparation route changed')
    tree.body = [node for node in tree.body if not (isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'")]
    namespace['__file__'] = str(Path(__file__).resolve())
    exec(compile(ast.fix_missing_locations(tree), __file__ + ':held actual archive flags', 'exec'), namespace)
    namespace['_assess'] = namespace['assess']
    namespace['ADMITTED'] = prior.HERE / (prefix + '-readout-admitted-plan-v3.json')
    affinity, _ = affinity_tree(index)
    exec(compile(affinity, __file__ + ':actual index affinity', 'exec'), namespace)
    return namespace


def main():
    # The frozen CLI/cost/output/source admission body executes unchanged; only
    # the declared prepared runtime and actual reader file identity differ.
    namespace = {**prior.main.__globals__, 'prepared': prepared, '__file__': __file__}
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__':
    main()
