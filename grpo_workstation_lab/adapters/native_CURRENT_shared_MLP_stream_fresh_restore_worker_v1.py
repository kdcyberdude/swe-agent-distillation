"""ROOT controlled CURRENT fresh restore; original full-call, state and zero-Step mechanics."""
import argparse
import ast
import copy
from pathlib import Path
from types import FunctionType, SimpleNamespace

import resum_native_K6_restore_only_v2 as original_restore
import native_CURRENT_shared_MLP_stream_runtime_v1 as current

globals().update({name: value for name, value in vars(original_restore).items()
    if not name.startswith('__')})
for _name, _value in tuple(vars(original_restore).items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(original_restore):
        globals()[_name] = current.bound(_value, globals())

SOURCE_RECORD = current.PACKET
RESTORE_PACKET = current.LAB / 'reports/native_CURRENT_shared_MLP_stream_fresh_v1_CPU_candidate.json'
_fresh_runtime = None


class NamespaceLearner:
    """Keep parser/audit globals visible after the original functions assign them."""
    def __init__(self, namespace):
        object.__setattr__(self, 'namespace', namespace)

    def __getattr__(self, name):
        return self.namespace[name]

    def __setattr__(self, name, value):
        self.namespace[name] = value


def prepare_learner(manifest):
    global learner, _fresh_runtime
    import resum_grpo_training_native_value_v6 as original
    original.configure_policy_factory('qat_bf16_recomputed_policy_v25')
    update_manifest = current.checked(manifest['CURRENT_update_manifest'])
    update = Path(manifest['update_dir']).resolve()
    require(update_manifest['kind'] == 'native_CURRENT_shared_MLP_stream_controlled_cycle_v1'
        and update_manifest['production_admission'] is False
        and update_manifest['campaign_counter_mutations'] == update_manifest['new_rollouts'] == 0
        and Path(update_manifest['resource_request']['artifact_root']).resolve() == update.parent
        and Path(update_manifest['admission_registry']).resolve()
            == Path(manifest['original_update_registry']).resolve(),
        'Actual controlled CURRENT export/registry identity required')
    metadata = controls.read_json(update / 'training_state.json')
    profile = metadata['runtime_contract']['controlled_CURRENT_execution']
    require(profile['profile'] == current.PROFILE and profile['arm'] in ('baseline', 'candidate')
        and profile['source_packet'] == {'path': str(current.PACKET), 'sha256': current.sha(current.PACKET)}
        and manifest['fresh_execution_profile'] == 'original_factory25_original_V8_strict_COMMON_no_shared_readers'
        and manifest['shared_backing_readers'] == 0,
        'Truthful original-factory fresh execution and exact controlled source required')
    _fresh_runtime = current.CurrentRuntime(SimpleNamespace(controlled_arm=profile['arm']), update_manifest, original)
    # Restore executes no backward. Configure the unchanged factory without
    # opening the candidate provider or importing its shared storage callers.
    _fresh_runtime.namespace['configure_policy_factory'] = _fresh_runtime._configure
    _fresh_runtime.namespace['restore_resume'] = _fresh_runtime._restore
    learner = NamespaceLearner(_fresh_runtime.namespace)


def checkpoint_identity(metadata, source, contract, prepared_sha, directory):
    count, consumed = metadata.get('updates_completed'), metadata.get('applied_prepared_sha256')
    require(metadata['contract'] == contract == learner.CONTRACT
        and metadata['source_sha256'] == source == controls.read_json(SOURCE_RECORD)['source_sha256']
        and metadata['base_sha256'] == controls.CHECKPOINT_SHA
        and type(count) is int and count == 5
        and isinstance(consumed, list) and len(consumed) == len(set(consumed)) == count
        and consumed[-1] == prepared_sha
        and all(re.fullmatch('[0-9a-f]{64}', value) for value in consumed)
        and metadata['source_policy_version'] == metadata['runtime_contract']['policy_version'] == 'native-p4'
        and metadata['policy_version'] == metadata['runtime_contract']['next_policy_version']
        and metadata['policy_version'] != 'base'
        and re.fullmatch('[0-9a-f]{64}', metadata['adapter_sha256'])
        and metadata['status'] == 'update_export_reload_complete_gpu_resume_evaluation_still_required',
        'Exact CURRENT source, original four-group history and one diagnostic update required')
    compatibility = current.checked(_fresh_runtime.manifest['original_resume_compatibility'])
    require(consumed[:-1] == compatibility['applied_prepared_sha256']
        and metadata['policy_version'] == 'native-p5-controlled-proof',
        'All four original consumed groups and exact diagnostic next policy required')
    ranks = metadata['rank_state_sha256']
    require(set(ranks) == set(map(str, range(6))) and all(set(row) == {'optimizer', 'rng'}
        and all(re.fullmatch('[0-9a-f]{64}', value) for value in row.values()) for row in ranks.values()),
        'All six optimizer/RNG hashes required')
    learner._RESUME_COMPATIBILITY = None
    learner.verify_resume(Path(directory), metadata['policy_version'], metadata['adapter_sha256'],
        metadata['base_sha256'], '0' * 64)


def restore_source_gate(manifest):
    packet = native.checked(manifest['restore_CPU_candidate'])
    require(manifest['restore_CPU_candidate'] == {'path': str(RESTORE_PACKET), 'sha256': current.sha(RESTORE_PACKET)}
        and packet['kind'] == 'native_CURRENT_shared_MLP_stream_fresh_v1_CPU_candidate'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False
        and all(manifest['source_sha256'].get(name) == digest for name, digest in packet['source_sha256'].items()),
        'Exact new fresh CPU source packet required')
    review = native.checked(manifest['independent_restore_source_review'])
    require(review['kind'] == 'native_CURRENT_shared_MLP_stream_fresh_v1_independent_source_review'
        and review['status'] == 'pass' and review['independent_review'] is True
        and review['source_sha256'] == packet['source_sha256']
        and review['reviewed_packet'] == manifest['restore_CPU_candidate'],
        'Independent exact CURRENT fresh source review required')
    gate.current_model()
    gate.launch_review(manifest['independent_V6_source_review'])
    gate.first_cycle_gate(manifest['first_actual_cycle'])


_tree = copy.deepcopy(original_restore._preflight_tree)
_tree.body[0].name = '_original_CURRENT_preflight'
_changes = {'kind': 0, 'prepare': 0}
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value == 'resum_grpo_training_native_value_v6':
        _node.value = current.DELTA['kind']; _changes['kind'] += 1
    if not hasattr(_node, 'body') or not isinstance(_node.body, list): continue
    for _index, _statement in reversed(list(enumerate(_node.body))):
        if isinstance(_statement, ast.Expr) and ast.unparse(_statement) == 'restore_source_gate(manifest)':
            _node.body.insert(_index + 1, ast.parse('prepare_learner(manifest)').body[0])
            _changes['prepare'] += 1
require(_changes == {'kind': 1, 'prepare': 1}, 'Only declared runtime/learner binding may change original preflight')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())


def preflight(path):
    import torch
    require(not torch.cuda.is_initialized(), 'Fresh CURRENT admission must precede CUDA')
    result = _original_CURRENT_preflight(path)
    require(not torch.cuda.is_initialized(), 'CPU fresh admission initialized CUDA')
    require(len(result[2].input_ids) == 1597 and sum(result[2].action_mask) == 295,
        'Full original group5 first call required')
    return result


def restore_mode():
    import torch
    require(not torch.cuda.is_initialized(), 'Set fresh COMMON before CUDA')
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Declared fresh COMMON workspace required')
    torch.use_deterministic_algorithms(True, warn_only=False)


_tree = copy.deepcopy(original_restore._run_tree)
_changes = {'import': 0, 'mode': 0}
for _node in ast.walk(_tree):
    if not hasattr(_node, 'body') or not isinstance(_node.body, list): continue
    for _index, _statement in reversed(list(enumerate(_node.body))):
        if isinstance(_statement, ast.Import) and len(_statement.names) == 1 \
                and _statement.names[0].name == 'resum_grpo_training_native_value_v6':
            _node.body.pop(_index); _changes['import'] += 1
        elif isinstance(_statement, ast.Assign) and ast.unparse(_statement.value) == 'preflight(path)':
            _node.body.insert(_index + 1, ast.parse('restore_mode()').body[0]); _changes['mode'] += 1
require(_changes == {'import': 1, 'mode': 1}, 'Only learner binding/COMMON may change original restore runtime')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
