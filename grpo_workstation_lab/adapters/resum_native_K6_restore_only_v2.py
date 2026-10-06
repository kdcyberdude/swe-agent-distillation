"""Explicit V6 zero-step restore; original full-call mechanics and audit gates."""
import ast
import copy
from types import FunctionType

import resum_native_K6_restore_only_v1 as _V6_restore_source
for name, value in _V6_restore_source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _V6_restore_source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _V6_restore_source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import resum_grpo_training_native_value_v6 as learner
import PP1_three_actor_K6_gate_v1 as gate

SOURCE_RECORD = learner.SOURCE_RECORD
RESTORE_PACKET = LAB / 'reports/resum_native_K6_V6_restore_v1_CPU_candidate.json'


def checkpoint_identity(metadata, source, contract, prepared_sha, directory):
    count, consumed = metadata.get('updates_completed'), metadata.get('applied_prepared_sha256')
    require(metadata['contract'] == contract == learner.CONTRACT and metadata['source_sha256'] == source == gate.source_pins()
        and metadata['base_sha256'] == controls.CHECKPOINT_SHA
        and type(count) is int and 1 <= count <= 6 and isinstance(consumed, list) and len(consumed) == count
        and len(set(consumed)) == count and consumed[-1] == prepared_sha
        and all(re.fullmatch('[0-9a-f]{64}', value) for value in consumed)
        and metadata['source_policy_version'] == metadata['runtime_contract']['policy_version']
        and metadata['policy_version'] == metadata['runtime_contract']['next_policy_version']
        and metadata['policy_version'] != 'base' and re.fullmatch('[0-9a-f]{64}', metadata['adapter_sha256'])
        and metadata['status'] == 'update_export_reload_complete_gpu_resume_evaluation_still_required',
        'Exact V6 source/contract, separate actual update count and last consumed original group required')
    ranks = metadata['rank_state_sha256']
    require(set(ranks) == set(map(str, range(6))) and all(set(row) == {'optimizer', 'rng'}
        and all(re.fullmatch('[0-9a-f]{64}', value) for value in row.values()) for row in ranks.values()),
        'All six original optimizer/RNG hashes required')
    # Existing full-state reader checks exact source/contract and every rank file.
    # A non-consumed sentinel is only for this restore-only reader; no group is applied.
    learner._RESUME_COMPATIBILITY = None
    learner.verify_resume(Path(directory), metadata['policy_version'], metadata['adapter_sha256'],
        metadata['base_sha256'], '0' * 64)


def restore_source_gate(manifest):
    packet = native.checked(manifest['restore_CPU_candidate'])
    require(Path(manifest['restore_CPU_candidate']['path']).resolve() == RESTORE_PACKET
        and packet['kind'] == 'resum_native_K6_V6_restore_v1_CPU_candidate'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and all(manifest['source_sha256'].get(relative) == digest for relative, digest in packet['source_sha256'].items()),
        'Exact additive CPU restore source packet required before CUDA')
    review = native.checked(manifest['independent_restore_source_review'])
    require(review['kind'] == 'resum_native_K6_V6_restore_v1_independent_source_review'
        and review['status'] == 'pass' and review['independent_review'] is True
        and review['source_sha256'] == packet['source_sha256']
        and review['reviewed_packet'] == manifest['restore_CPU_candidate'], 'Independent exact restore source review required before CUDA')
    gate.current_model(); gate.launch_review(manifest['independent_V6_source_review'])
    gate.first_cycle_gate(manifest['first_actual_cycle'])


_preflight_tree = ast.parse(inspect.getsource(_V6_restore_source.preflight))
_preflight_changes = {'kind': 0, 'id': 0, 'registry': 0, 'review': 0, 'runtime': 0, 'policy': 0, 'directory': 0, 'source_gate': 0}
for node in ast.walk(_preflight_tree):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        replacements = {'resum_native_K6_restore_parent_v1': ('kind', 'resum_native_K6_restore_parent_v3'),
            r'RESUMNATIVEK6RESTORE[0-9]+': ('id', r'RESUMNATIVEK6RESTOREV6[A-Z0-9]{1,32}'),
            'resum_grpo_training_native_value_admissions_v4': ('registry', 'resum_grpo_training_native_value_admissions_v6'),
            'resum_grpo_training_native_value_v4_source_review': ('review', 'resum_grpo_training_native_value_v6_source_review'),
            'resum_grpo_training_native_value_v4': ('runtime', 'resum_grpo_training_native_value_v6')}
        if node.value in replacements:
            key, node.value = replacements[node.value]; _preflight_changes[key] += 1
    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'learner.validate_rollouts':
        require(isinstance(node.args[1], ast.Constant) and node.args[1].value == 'base', 'Original policy role boundary changed')
        node.args[1] = ast.parse("metadata['source_policy_version']", mode='eval').body; _preflight_changes['policy'] += 1
    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'checkpoint_identity':
        node.args.append(ast.Name(id='update', ctx=ast.Load())); _preflight_changes['directory'] += 1
for index, node in reversed(list(enumerate(_preflight_tree.body[0].body))):
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'pins':
        _preflight_tree.body[0].body.insert(index, ast.parse('restore_source_gate(manifest)').body[0]); _preflight_changes['source_gate'] += 1
require(_preflight_changes == dict.fromkeys(_preflight_changes, 1), 'Exact preserved preflight boundaries required')
exec(compile(ast.fix_missing_locations(_preflight_tree), __file__, 'exec'), globals())
_admitted_preflight = preflight


def preflight(path):
    import torch
    require(not torch.cuda.is_initialized(), 'V6 restore admission must precede CUDA initialization')
    result = _admitted_preflight(path)
    require(not torch.cuda.is_initialized(), 'V6 restore CPU admission initialized CUDA')
    return result


_run_tree = copy.deepcopy(_V6_restore_source._restore_tree)
_run_changes = {'learner': 0, 'count': 0, 'consumed': 0, 'AdamW_step': 0}
for node in ast.walk(_run_tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == 'resum_grpo_training_native_value_v4':
                alias.name = 'resum_grpo_training_native_value_v6'; _run_changes['learner'] += 1
    if isinstance(node, ast.Dict):
        for index, key in enumerate(node.keys):
            if isinstance(key, ast.Constant) and key.value == 'updates_completed_unchanged':
                require(ast.unparse(node.values[index]) == '1', 'Original restore-only update count boundary changed')
                node.values[index] = ast.parse("metadata['updates_completed']", mode='eval').body; _run_changes['count'] += 1
    if isinstance(node, ast.Subscript) and ast.unparse(node) == "metadata['applied_prepared_sha256'][0]":
        node.slice = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(1)); _run_changes['consumed'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node) == "set(actual_state['optimizer_step_values']) == {1.0}":
        node.comparators[0] = ast.parse("{float(metadata['updates_completed'])}", mode='eval').body; _run_changes['AdamW_step'] += 1
require(_run_changes == dict.fromkeys(_run_changes, 1), 'Exact unchanged full-call runtime boundaries required')
exec(compile(ast.fix_missing_locations(_run_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
