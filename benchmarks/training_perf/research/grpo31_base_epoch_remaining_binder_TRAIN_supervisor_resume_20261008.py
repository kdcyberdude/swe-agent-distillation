"""Bounded original TRAIN attempts sharing one genuine immutable BASE epoch."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as original
from grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008 import known_launch_identity

HERE = Path(__file__).resolve().parent
PRESPEC = HERE / 'grpo31-base-remaining-independent-TRAIN-K6-persistent-resume-20261008-prespec-v2.json'
PRESPEC_SHA = 'c84b08fc05460ed3b91948b10ac6a883160551d104666e263b3bbdd76b838c49'
ORIGINAL_SHA = '164e241e4a1ef28b05872386b7640f6b3336a97573ab1a7d7e2c7493213559dd'
SCOPE = 'GENUINE_TRAIN_BASE_STABLE_OR_MULTIPLE_EPOCH_K6'


def names(epoch):
    if type(epoch) is not int or not 0 <= epoch < 6: raise ValueError('Original K6 permits at most six actual epochs')
    return 'grpo31-base-remaining-independent-TRAIN-epoch' + str(epoch) + '-resume-20261008'


def prescribed_gate(plan):
    if hashlib.sha256(PRESPEC.read_bytes()).hexdigest() != PRESPEC_SHA: raise ValueError('Independent original TRAIN prespec changed')
    prespec = json.loads(PRESPEC.read_text()); start = plan['bounded_attempt_index']; epoch = plan['epoch_index']
    if not (plan['task'] == {'task_number': 6, 'instance_id': 'rich_3882', 'partition': 'train'}
        and plan['seeds'] == prespec['seeds'] and type(start) is int and 0 <= start < 6
        and type(epoch) is int and 0 <= epoch <= start and plan['pending_attempt_indices'] == list(range(start, 6))
        and plan['group_contract_kind'] == 'grpo31_TRAIN_stable_policy_epoch_group_v1'
        and plan['initial_completed_attempts'] == start):
        raise ValueError('Exact independently prescribed TRAIN task/six seeds/pending suffix required')
    if epoch == 0:
        if start != 0 or 'prior_partial_group' in plan: raise ValueError('First actual TRAIN epoch has no earned prefix')
    else:
        link = plan['prior_partial_group']; group = json.loads(Path(link['path']).read_text())
        if (hashlib.sha256(Path(link['path']).read_bytes()).hexdigest() != link['sha256']
            or hashlib.sha256(Path(link['source_admission']['path']).read_bytes()).hexdigest() != link['source_admission']['sha256']
            or group['schema'] != 'grpo31_TRAIN_stable_policy_epoch_group_v1'
            or group['completed_attempts'] != start or group['pending_attempts'] != 6 - start
            or group['instance_id'] != 'rich_3882' or group['prespecified_seeds'] != prespec['seeds']
            or group['optimizer_admission'] is not False
            or [row['rollout_index'] for row in group['episodes']] != list(range(start))
            or [row['seed'] for row in group['episodes']] != prespec['seeds'][:start]):
            raise ValueError('Only actual root-earned contiguous TRAIN prefix permits another policy epoch')
    return {'schema': 'grpo31_independent_TRAIN_pending_suffix_admission_v1', 'epoch_index': epoch,
        'completed_attempts_before_epoch': start, 'pending_attempt_indices': list(range(start, 6)),
        'planned_denominator': 6, 'new_actual_policy_epoch_required': True,
        'insufficient_lifetime_creates_no_attempt_or_reward': True, 'optimizer_admission': False}


def tree(epoch):
    if hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError('Frozen complete original supervisor namespace changed')
    value = copy.deepcopy(original.tree(2)[0]); prefix = names(epoch)
    routes = {original.names(2) + '-preparation-v4.json': prefix + '-preparation-v1.json',
        original.names(2) + '-admitted-plan-v5.json': prefix + '-admitted-plan-v2.json'}
    seams = dict.fromkeys((*routes, 'service', 'entry', 'binding', 'capture', 'episode_capture', 'cleanup', 'attempt_loop'), 0)
    for node in ast.walk(value):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in routes:
            seams[node.value] += 1; node.value = routes[node.value]
        if isinstance(node, ast.Constant) and node.value == 'GENUINE_BASE_DUAL_SCOPE_ONE_ATTEMPT':
            node.value = SCOPE; seams['binding'] += 1
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == 'grpo31_genuine_service_v2_resume_20261008':
                    alias.name = 'grpo31_base_epoch_remaining_binder_TRAIN_service_resume_20261008'; seams['service'] += 1
                elif alias.name == 'grpo31_base_epoch_next_episode_resume_20261008':
                    alias.name = 'grpo31_base_epoch_remaining_binder_TRAIN_episode_resume_20261008'; seams['entry'] += 1
        if isinstance(node, ast.Call) and ast.unparse(node) == "p.identity(p.Ops(), manifest['unit'], allowed, invocation=invocation)":
            node.func = ast.Name(id='known_launch_identity', ctx=ast.Load()); node.args[0] = ast.Name(id='p', ctx=ast.Load())
            node.keywords.extend([ast.keyword(arg='deadline', value=ast.parse('min(launches[name] + LAUNCH_MAX, began + PRELAUNCH_MAX)', mode='eval').body),
                ast.keyword(arg='audit_path', value=ast.parse("out / 'owner-identity-capture-v1.json'", mode='eval').body)])
            seams['capture'] += 1
        if isinstance(node, ast.Call) and ast.unparse(node) == "p.identity(p.Ops(), episode_manifest['unit'], allowed, invocation=invocation)":
            node.func = ast.Name(id='known_launch_identity', ctx=ast.Load()); node.args[0] = ast.Name(id='p', ctx=ast.Load())
            node.keywords.extend([ast.keyword(arg='deadline', value=ast.parse("min(episode['launch_monotonic'] + LAUNCH_MAX, lifetime['attempt_deadline_monotonic'])", mode='eval').body),
                ast.keyword(arg='audit_path', value=ast.parse("episode_out / 'owner-identity-capture-v1.json'", mode='eval').body)])
            seams['episode_capture'] += 1
        if isinstance(node, ast.ImportFrom) and node.module == 'real5_cleanup_v1':
            node.module = 'grpo31_base_epoch_remaining_binder_TRAIN_cleanup_resume_20261008'
            node.names = [ast.alias(name='prepared_cleanup', asname='prepared_cleanup')]; seams['cleanup'] += 1
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'AttemptDockerCleanup':
            node.func = ast.Call(func=ast.Name(id='prepared_cleanup', ctx=ast.Load()), args=[], keywords=[])
        if isinstance(node, ast.Subscript) and ast.unparse(node) == "episode_manifest['episodes'][2]":
            node.slice = ast.parse("episode_manifest['bounded_attempt_index']", mode='eval').body
    execute = next(node for node in value.body if isinstance(node, ast.FunctionDef) and node.name == 'execute')
    body = next(node for node in execute.body if isinstance(node, ast.Try))
    start = next(i for i, node in enumerate(body.body) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'args' for target in node.targets))
    block = body.body[start:]
    if not (ast.unparse(block[-1]).startswith("d.require(result['result']['status'] == 'complete'")
        and ast.unparse(block[0]).startswith('args = SimpleNamespace(')):
        raise ValueError('Exact original independently capped attempt launch block required')
    index_seams = {'manifest': 0, 'command': 0, 'fresh_id': 0, 'service_id': 0}
    for node in ast.walk(ast.Module(body=block, type_ignores=[])):
        if isinstance(node, ast.keyword) and node.arg == 'bounded_attempt_index' and isinstance(node.value, ast.Constant) and node.value.value == 2:
            node.value = ast.Name(id='attempt_index', ctx=ast.Load()); index_seams['manifest'] += 1
        if isinstance(node, ast.keyword) and node.arg == 'id' and ast.unparse(node.value) == "plan['episode_id']":
            node.value = ast.parse("plan['episode_id'] + 'ATTEMPT' + str(attempt_index)" if index_seams['fresh_id'] == 0
                else "episode_manifest['id']", mode='eval').body
            index_seams['fresh_id' if index_seams['fresh_id'] == 0 else 'service_id'] += 1
        if isinstance(node, ast.List):
            for i in range(len(node.elts) - 1):
                if isinstance(node.elts[i], ast.Constant) and node.elts[i].value == '--index' and isinstance(node.elts[i+1], ast.Constant) and node.elts[i+1].value == '2':
                    node.elts[i+1] = ast.parse('str(attempt_index)', mode='eval').body; index_seams['command'] += 1
    if set(index_seams.values()) != {1}: raise ValueError('Exactly four current prescribed attempt routes required')
    boundary = ast.parse("""
try:
    pass
except ValueError as admission_error:
    if (attempt_index == plan['bounded_attempt_index'] or str(admission_error) not in (
        'BOTH actual services need full1800s attempt+validation+owned-drain margin',
        'Original attempt plus closure cannot fit controller envelope')):
        raise
    pending_budget_stop = dict(next_attempt_index=attempt_index, reason=str(admission_error),
        monotonic=time.monotonic(), no_attempt_started=True, reward_created=False)
    episode_manifest = d.read(attempt_results[-1]['manifest']['path'])
    break
""").body[0]
    after = ast.parse("""
attempt_results.append(dict(attempt_index=attempt_index, seed=plan['seeds'][attempt_index],
    manifest=dict(path=str(episode_out/'manifest.json'),sha256=d.sha(episode_out/'manifest.json')),
    bounded_result=dict(path=str(episode_out/'bounded-episode-result.json'),sha256=d.sha(episode_out/'bounded-episode-result.json')),
    actual_original_episode_result=result['result'], actual_owner=owner,
    terminal_owned=p.terminal_owned(p.Ops(),owner), actual_lifetime=lifetime))
d.write(output/('attempt'+str(attempt_index)+'-completed-handoff.json'),attempt_results[-1])
""").body
    boundary.body = [*block, *after]
    body.body[start:] = [ast.For(target=ast.Name(id='attempt_index', ctx=ast.Store()),
        iter=ast.parse("plan['pending_attempt_indices']", mode='eval').body, body=[boundary], orelse=[])]
    seams['attempt_loop'] = 1
    execute.body[0:0] = ast.parse('attempt_results = []; pending_budget_stop = None').body
    for node in ast.walk(execute):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'dict' and any(k.arg == 'planned_group_denominator' for k in node.keywords):
            if any(k.arg == 'service_manifests' for k in node.keywords):
                node.keywords.extend([ast.keyword(arg='attempt_results', value=ast.Name(id='attempt_results', ctx=ast.Load())),
                    ast.keyword(arg='pending_budget_stop', value=ast.Name(id='pending_budget_stop', ctx=ast.Load())),
                    ast.keyword(arg='group_contract_kind', value=ast.Constant('grpo31_TRAIN_stable_policy_epoch_group_v1'))])
    if set(seams.values()) != {1}: raise ValueError('Exactly prescribed TRAIN supervisor source seams required: ' + repr(seams))
    return ast.fix_missing_locations(value), seams, index_seams


def prepared(epoch):
    namespace = original.prepared(2)
    namespace.update(__name__='_grpo31_original_TRAIN_stable_epoch', __file__=str(Path(__file__).resolve()),
        partial_gate=prescribed_gate, known_launch_identity=known_launch_identity)
    exec(compile(tree(epoch)[0], __file__, 'exec'), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    parser.add_argument('--capacity', action='store_true'); parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.capacity:
        if args.manifest is None or args.output is None: raise ValueError('Actual original capacity manifest/output required')
        prepared(0)['service'].request(args.manifest.resolve(), args.output.resolve(), capacity=True)
    elif args.run:
        if args.plan is None or args.output is None: raise ValueError('Exact root-admitted original TRAIN plan/output required')
        epoch = json.loads(args.plan.read_text())['epoch_index']
        prepared(epoch)['execute'](args.output.resolve(), args.plan.resolve())
    else: print('{"status":"DEFAULT_OFF","GPU_calls":0,"service_launches":0,"episode_attempts":0}')


if __name__ == '__main__': main()
