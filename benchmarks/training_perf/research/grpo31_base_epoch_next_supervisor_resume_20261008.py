"""Default-off original BASE next attempt with a pinned admitted prefix."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

import grpo31_base_epoch_group_supervisor_resume_20261008 as prior

HERE = Path(__file__).resolve().parent
SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = 'ed7dc68b9d8040da6bd6f59100130b963d8746675b4aca8dcc8a8b45b998d164'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen seed1 supervisor changed')


def names(index):
    if type(index) is not int or index not in (2, 3, 4, 5):
        raise ValueError('Exactly original attempt2..5 required')
    return 'grpo31-base-epoch-group-seed' + str(index) + '-resume-20261008'


def partial_gate(plan):
    index = plan['bounded_attempt_index']
    names(index)
    spec = plan['prior_partial_group']
    if spec is None or set(spec) != {'path', 'sha256', 'source_admission'}:
        raise ValueError('Latest independently admitted partial BASE prefix required')
    if prior.d.sha(spec['path']) != spec['sha256']:
        raise ValueError('Latest prior partial BASE group changed')
    authority = spec['source_admission']
    if set(authority) != {'path', 'sha256'} or prior.d.sha(authority['path']) != authority['sha256']:
        raise ValueError('Latest root partial-group source admission changed')
    group = prior.d.read(spec['path'])
    require = prior.d.require
    require(group['schema'] == 'grpo31_BASE_per_attempt_epoch_group_v1'
            and group['status'] == 'PARTIAL_BASE_EPOCH_BINDING_ONLY'
            and group['completed_attempts'] == index and group['pending_attempts'] == 6 - index
            and group['prespecified_seeds'] == plan['seeds']
            and group['instance_id'] == plan['task']['instance_id']
            and len(group['episodes']) == len(group['per_attempt_epochs']) == index
            and group['no_fake_common_epoch'] is True and group['same_attempt_counted_once'] is True
            and group['records'] is None and group['optimizer_admission'] is False
            and group['full_cycle_admission'] is False and group['automatic_promotion'] is False,
            'Exact earned prefix only; no missing/duplicate/common-epoch/optimizer handoff')
    from grpo31_base_epoch_group_v2_resume_20261008 import epoch_identity, SEEDS
    require(plan['seeds'] == SEEDS and [row['rollout_index'] for row in group['episodes']] == list(range(index))
            and [row['seed'] for row in group['episodes']] == plan['seeds'][:index]
            and [row['attempt_index'] for row in group['per_attempt_epochs']] == list(range(index))
            and [row['seed'] for row in group['per_attempt_epochs']] == plan['seeds'][:index],
            'All original six seeds intact; prior completed attempts retained once in order')
    epochs = [json.dumps(epoch_identity(row['binding']), sort_keys=True, separators=(',', ':'))
              for row in group['per_attempt_epochs']]
    require(len(set(epochs)) == index, 'Each prior attempt requires its actual distinct owner epoch')
    return dict(prior_partial_group=spec, prescribed_attempt_index=index, prescribed_seed=plan['seeds'][index],
        previous_completed_attempts=index, planned_denominator=6, previous_attempts_counted_once=True,
        future_case_CURRENT_export_required=True, no_common_epoch_rebinding=True, optimizer_admission=False)


def tree(index):
    prefix = names(index)
    result = copy.deepcopy(prior._tree)
    replacements = {
        'grpo31-base-epoch-group-seed1-resume-20261008-preparation-v1.json': prefix + '-preparation-v1.json',
        'grpo31-base-epoch-group-seed1-resume-20261008-admitted-plan-v2.json': prefix + '-admitted-plan-v2.json',
        'grpo31_base_epoch_group_episode_resume_20261008': 'grpo31_base_epoch_next_episode_resume_20261008'}
    seams = {name: 0 for name in replacements}
    seams.update(index_manifest=0, index_command=0, index_cleanup=0)
    for node in ast.walk(result):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            seams[node.value] += 1; node.value = replacements[node.value]
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in replacements:
                    seams[alias.name] += 1; alias.name = replacements[alias.name]
        if isinstance(node, ast.keyword) and node.arg == 'bounded_attempt_index' and isinstance(node.value, ast.Constant) and node.value.value == 1:
            node.value.value = index; seams['index_manifest'] += 1
        if isinstance(node, ast.List):
            for i in range(len(node.elts) - 1):
                if isinstance(node.elts[i], ast.Constant) and node.elts[i].value == '--index' and isinstance(node.elts[i + 1], ast.Constant) and node.elts[i + 1].value == '1':
                    node.elts[i + 1].value = str(index); seams['index_command'] += 1
        if isinstance(node, ast.Subscript) and ast.unparse(node) == "episode_manifest['episodes'][1]":
            node.slice.value = index; seams['index_cleanup'] += 1
    if any(value != 1 for value in seams.values()):
        raise ValueError('Exact next attempt route seams differ: ' + repr(seams))
    return ast.fix_missing_locations(result), seams, replacements


def prepared(index):
    source_tree, _, _ = tree(index)
    namespace = {'__name__': '_grpo31_original_next_attempt', '__file__': str(Path(__file__).resolve()),
                 'partial_gate': partial_gate, 'inspection_safe_drain': prior.inspection_safe_drain}
    exec(compile(source_tree, __file__, 'exec'), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0,"services":0}')
        return
    if args.plan is None or args.output is None:
        raise ValueError('Root admitted plan/fresh output required')
    index = json.loads(args.plan.read_text())['bounded_attempt_index']
    prepared(index)['main']()


if __name__ == '__main__':
    main()
