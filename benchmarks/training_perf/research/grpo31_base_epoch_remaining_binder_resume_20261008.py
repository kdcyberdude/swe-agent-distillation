"""Default-off exact original BASE binder for earned contiguous prefixes 3–6."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

SOURCE = Path(__file__).with_name('grpo31_base_epoch_group_resume_20261008.py')
SOURCE_SHA = '43a7b1527da1875691043af27e6852b5bba2e64b215069d36a6870ce606155fe'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen original typed BASE binder changed')
HERE = SOURCE.parent


def names(maximum):
    if type(maximum) is not int or maximum not in (3, 4, 5, 6):
        raise ValueError('Only original completed prefixes3..6 required')
    return 'grpo31-base-remaining-prefix' + str(maximum) + '-resume-20261008'


def descriptor(value, authority=False):
    wanted = {'path', 'sha256'} if authority else {'path', 'sha256', 'source_admission'}
    if not isinstance(value, dict) or set(value) != wanted or type(value['path']) is not str or not Path(value['path']).is_absolute():
        raise ValueError('Concrete exact absolute root-pinned artifact required')
    if type(value['sha256']) is not str or len(value['sha256']) != 64 or any(c not in '0123456789abcdef' for c in value['sha256']):
        raise ValueError('Concrete SHA256 required')
    if not authority: descriptor(value['source_admission'], True)


def prefix_gate(spec, namespace):
    require, read, sha = (namespace[name] for name in ('require', 'read', 'sha'))
    maximum = spec['maximum_completed_attempts']; names(maximum)
    descriptor(spec['prior_partial_group']); descriptor(spec['root_source_admission'], True)
    require(len(spec['exports']) == maximum and spec['exports'][:2] == spec['earned_export_prefix'],
            'Exactly the complete admitted prefix; original earned attempts0/1 retained once')
    for value in spec['exports']: descriptor(value)
    fixed = spec['fixed_prior_partial_group']
    require(fixed is None or spec['prior_partial_group'] == fixed, 'Known root-admitted preceding prefix changed')
    item = spec['prior_partial_group']; authority = item['source_admission']
    require(sha(item['path']) == item['sha256'] and sha(authority['path']) == authority['sha256'],
            'Actual latest root-admitted prefix and authority changed')
    group = read(item['path']); count = maximum - 1
    require(group['schema'] == 'grpo31_BASE_per_attempt_epoch_group_v1'
        and group['status'] == 'PARTIAL_BASE_EPOCH_BINDING_ONLY' and group['completed_attempts'] == count
        and group['pending_attempts'] == 6 - count and group['prespecified_seeds'] == namespace['SEEDS']
        and group['instance_id'] == spec['instance_id'] and group['base_checkpoint_sha256'] == spec['base_checkpoint_sha256']
        and group['export_bindings'] == spec['exports'][:count]
        and len(group['episodes']) == len(group['per_attempt_epochs']) == count
        and group['records'] is None and group['no_fake_common_epoch'] is True and group['same_attempt_counted_once'] is True
        and all(group[name] is False for name in ('optimizer_admission', 'full_cycle_admission', 'quality_admission', 'automatic_promotion')),
        'Exact preceding partial prefix required; no missing/rebound/duplicate/optimizer/quality claim')
    require([row['rollout_index'] for row in group['episodes']] == list(range(count))
        and [row['seed'] for row in group['episodes']] == namespace['SEEDS'][:count]
        and [row['attempt_index'] for row in group['per_attempt_epochs']] == list(range(count))
        and [row['seed'] for row in group['per_attempt_epochs']] == namespace['SEEDS'][:count],
        'Prespecified original indices and seeds retained in order')
    epochs = [json.dumps(namespace['epoch_identity'](row['binding']), sort_keys=True, separators=(',', ':'))
              for row in group['per_attempt_epochs']]
    require(len(set(epochs)) == count, 'Every preceding attempt retains its distinct real owner epoch')


def tree(maximum):
    prefix = names(maximum); result = ast.parse(SOURCE.read_text())
    replacements = {
        'grpo31-base-epoch-group-resume-20261008-preparation-v1.json': prefix + '-preparation-v1.json',
        'grpo31-base-epoch-group-resume-20261008-admitted-plan-v2.json': prefix + '-admitted-plan-v2.json',
        'Only earned first-attempt export then explicitly admitted seed1 partial handoff':
            'Exactly all earned original exports through the admitted prefix required'}
    seams = {name: 0 for name in replacements}; seams.update(affinity=0, maximum=0, prior_field=0, prefix_gate=0)
    for node in ast.walk(result):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            seams[node.value] += 1; node.value = replacements[node.value]
        if isinstance(node, ast.Call) and ast.unparse(node) == 'os.sched_setaffinity(0, {36, 37})':
            node.args[1] = ast.Set(elts=[ast.Constant(46)]); seams['affinity'] += 1
        if isinstance(node, ast.Compare) and ast.unparse(node) == "1 <= len(spec['exports']) <= spec['maximum_completed_attempts'] == 2":
            replacement = ast.parse(f"len(spec['exports']) == spec['maximum_completed_attempts'] == {maximum}", mode='eval').body
            node.__dict__.clear(); node.__dict__.update(replacement.__dict__); seams['maximum'] += 1
        if isinstance(node, ast.Tuple) and ast.unparse(node) == "('dispatch_admitted', 'default_off', 'source_sha256', 'exports')":
            node.elts.append(ast.Constant('prior_partial_group')); seams['prior_field'] += 1
        if isinstance(node, ast.FunctionDef) and node.name == 'main':
            for index, statement in enumerate(node.body):
                if ast.unparse(statement) == 'exports = []':
                    node.body.insert(index, ast.parse('prefix_gate(spec)').body[0]); seams['prefix_gate'] += 1; break
    if set(seams.values()) != {1}: raise ValueError('Exact binder metadata/CPU/prefix seams changed: ' + repr(seams))
    return ast.fix_missing_locations(result), seams, replacements


def prepared(maximum):
    source_tree, _, _ = tree(maximum)
    namespace = {'__name__': '_grpo31_earned_remaining_prefix', '__file__': str(Path(__file__).resolve())}
    namespace['prefix_gate'] = lambda spec: prefix_gate(spec, namespace)
    exec(compile(source_tree, __file__, 'exec'), namespace)
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"optimizer_steps":0,"payload_reads":0}'); return
    if args.plan is None or args.output is None: raise ValueError('Exact root plan/fresh output required')
    maximum = json.loads(args.plan.read_text())['maximum_completed_attempts']
    prepared(maximum)['main']()


if __name__ == '__main__': main()
