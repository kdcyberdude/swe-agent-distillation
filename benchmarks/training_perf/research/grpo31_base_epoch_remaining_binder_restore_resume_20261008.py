"""Source-staged exact original first-update adapter/Adam/RNG zero-step restore."""
import argparse
import ast
from pathlib import Path
import sys
from types import FunctionType

import grpo31_base_epoch_remaining_binder_learner_resume_20261008 as learning

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / 'grpo_workstation_lab/adapters/resum_native_K6_restore_only_v1.py'
SOURCE_SHA = '779353a16bc577d2e1c7dfa3caf332fc4407b25973a9d6ae5a4b1ec9b0fb9b65'


def trees(original_restore_tree):
    import copy
    preflight = next(node for node in ast.parse(SOURCE.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'preflight')
    run = copy.deepcopy(original_restore_tree)
    replacements = {
        'resum_native_K6_restore_parent_v1': 'grpo31_BASE_epoch_native_restore_parent_v1',
        'resum_grpo_training_native_value_admissions_v4': 'grpo31_BASE_epoch_native_value_admissions_v1',
        'resum_grpo_training_native_value_v4_source_review': 'grpo31_BASE_epoch_native_value_source_review_v1',
        'resum_grpo_training_native_value_v4': learning.KIND}
    seams = {key: 0 for key in replacements}; imports = 0
    for node in ast.walk(preflight):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            seams[node.value] += 1; node.value = replacements[node.value]
    for function in run.body:
        if isinstance(function, ast.FunctionDef):
            for index, node in enumerate(function.body):
                if (isinstance(node, ast.Import) and len(node.names) == 1
                    and node.names[0].name == 'resum_grpo_training_native_value_v4' and node.names[0].asname == 'learner'):
                    function.body[index] = ast.parse('learner = prepared_learner').body[0]; imports += 1
    if set(seams.values()) != {1} or imports != 1: raise ValueError('Exact original restore provenance/import seams changed')
    return ast.fix_missing_locations(ast.Module(body=[preflight], type_ignores=[])), ast.fix_missing_locations(run), seams


def prepared():
    if learning.handoff.sha(SOURCE) != SOURCE_SHA: raise ValueError('Original first-update restore source changed')
    sys.path.insert(0, str(SOURCE.parent))
    import resum_native_K6_restore_only_v1 as source
    namespace = {key: value for key, value in source.__dict__.items() if not key.startswith('__')}
    namespace.update(__name__='_grpo31_BASE_epoch_native_restore', __file__=str(Path(__file__).resolve()))
    for key, value in source.__dict__.items():
        if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
            bound = FunctionType(value.__code__, namespace, value.__name__, value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__; namespace[key] = bound
    namespace['learner'] = namespace['prepared_learner'] = learning.RuntimeView(learning.prepared())
    namespace['SOURCE_RECORD'] = learning.SOURCE_RECORD
    preflight, run, _ = trees(source._restore_tree)
    exec(compile(preflight, __file__, 'exec'), namespace)
    exec(compile(run, __file__, 'exec'), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--manifest', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"optimizer_steps":0}'); return
    if args.manifest is None: raise ValueError('Exact root-owned first-update restore manifest required')
    prepared()['run'](args.manifest)


if __name__ == '__main__': main()
