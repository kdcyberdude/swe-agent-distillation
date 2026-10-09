"""Default-off next original BASE attempt; dispatch the existing execute entry."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

import grpo31_base_epoch_next_supervisor_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '2223debe5967a9ad001dcf2b240f85adb21682d5fa24e5ebdb2afdf3d58570b5'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen next supervisor changed')
names = prior.names
partial_gate = prior.partial_gate


def tree(index):
    result, _, _ = prior.tree(index)
    result = copy.deepcopy(result)
    prefix = names(index)
    replacements = {
        prefix + '-preparation-v1.json': prefix + '-preparation-v2.json',
        prefix + '-admitted-plan-v2.json': prefix + '-admitted-plan-v3.json'}
    seams = {name: 0 for name in replacements}
    for node in ast.walk(result):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            seams[node.value] += 1
            node.value = replacements[node.value]
    if set(seams.values()) != {1}:
        raise ValueError('Exactly two appended preparation/admission routes required')
    return ast.fix_missing_locations(result), seams, replacements


def prepared(index):
    source_tree, _, _ = tree(index)
    namespace = {'__name__': '_grpo31_original_next_attempt_v2',
                 '__file__': str(Path(__file__).resolve()), 'partial_gate': partial_gate,
                 'inspection_safe_drain': prior.prior.inspection_safe_drain}
    exec(compile(source_tree, __file__, 'exec'), namespace)
    if not callable(namespace.get('execute')):
        raise ValueError('Original supervisor must expose execute')
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); parser.add_argument('--capacity', action='store_true')
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.capacity:
        if args.manifest is None or args.output is None:
            raise ValueError('Capacity manifest/output required')
        prepared(2)['service'].request(args.manifest.resolve(), args.output.resolve(), capacity=True)
        return
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"services":0}')
        return
    if args.plan is None or args.output is None:
        raise ValueError('Root admitted plan/fresh output required')
    index = json.loads(args.plan.read_text())['bounded_attempt_index']
    prepared(index)['execute'](args.output.resolve(), args.plan.resolve())


if __name__ == '__main__':
    main()
