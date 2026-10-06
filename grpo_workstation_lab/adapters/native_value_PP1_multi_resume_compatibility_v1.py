"""Explicit V4/V5 to V6 proof-namespace compatibility; checkpoint bytes stay intact."""
import argparse
import json
from pathlib import Path

import native_current_density_probe_v1 as source
import native_current_policy_geometry_dispatch_v1 as single
import native_value_V4_PP1_resume_compatibility_v1 as v4_compatibility

KIND = 'native_value_V4_V5_to_V6_PP1_multi_resume_compatibility_v1'
ORIGINAL_PACKETS = {
    'resum_grpo_training_native_value_v4': ('resum_grpo_training_native_value_v4_CPU_candidate.json',
        '4f37115d9d47a1bac46a7eea40108d6d56ca47fb8e586c06221f49e1d3ee5a93'),
    'resum_grpo_training_native_value_v5': ('resum_grpo_training_native_value_v5_PP1_CPU_candidate.json',
        '8d12fdbf06dce136301fb3c68e2c879bdcffc70d6ee26506195d9aec7b2a5447')}


def original_learner(kind):
    if kind == 'resum_grpo_training_native_value_v4':
        import resum_grpo_training_native_value_v4 as previous
    elif kind == 'resum_grpo_training_native_value_v5':
        import resum_grpo_training_native_value_v5 as previous
    else: raise ValueError('Only original exact V4/V5 checkpoint kinds supported')
    return previous


def contract_delta(old, new):
    if old.get('kind') not in ORIGINAL_PACKETS: raise ValueError('Exact original V4/V5 contract required')
    expected = {**old, 'kind': 'resum_grpo_training_native_value_v6',
        'native_current_policy_witness': 'explicit_three_PP1_all60_per_attempt_owner_selected_nonzero_adapter_bytes',
        'native_policy_binding_schemas': [2], 'acting_actor_count': 3, 'per_attempt_actor_binding_required': True}
    source.require(new == expected, 'Only explicit per-attempt proof geometry and source namespace changes compatible')


def original_single_proof(metadata):
    if metadata['contract']['kind'].endswith('v4'):
        return v4_compatibility.original_pp3_proof(metadata)
    runtime = metadata['runtime_contract']
    link = {'path': runtime['native_current_values_path'], 'sha256': runtime['native_current_values_sha256']}
    native = source.checked(link); group = source.checked(native['complete_group_binding'])
    binding = single.validate_binding(native['binding'])
    source.require(native['schema_version'] == 1 and native['kind'] == 'resum_native_current_action_values_v1'
        and native['status'] == 'complete' and native['density_basis'] == original_learner(metadata['contract']['kind']).HEAD_MODE
        and native['policy_version'] == runtime['policy_version'] == group['policy_version']
        and native['policy_checkpoint'] == binding['policy']['checkpoint'] == group['checkpoint_id']
        and native['base_checkpoint_sha256'] == metadata['base_sha256']
        and native['prepared_rollouts_sha256'] == runtime['prepared_sha256'] == metadata['applied_prepared_sha256'][-1]
        and runtime['next_policy_version'] == metadata['policy_version']
        and all(runtime.get(key) == value for key, value in metadata['contract'].items())
        and native['current_density_independently_recomputed'] is True
        and native['original_behavior_scores_replaced'] is False and native['optimizer_steps_during_native_collection'] == 0
        and group['planned_rollouts'] == len(group['episodes']) == 6
        and len(native['cases']) == len(group['all_agent_cases']) == runtime['acting_calls'] == group['total_raw_agent_calls']
        and runtime['action_tokens'] == group['total_raw_agent_actions']
        and all(item['density_mode'] == native['density_basis'] and
            (item['rollout_id'], item['episode_segment_index']) == (case['rollout_id'], case['episode_segment_index'])
            for item, case in zip(native['cases'], group['all_agent_cases'])), 'Every original single-owner V5 proof must remain intact')
    return {'native_current_values': link, 'complete_group_binding': native['complete_group_binding'],
        'binding_schema_version': binding['schema_version'],
        'acting_pp_ranks': [worker['pp_rank'] for worker in binding['acting']['workers']],
        'original_calls': runtime['acting_calls'], 'original_actions': runtime['action_tokens'],
        'original_proof_reinterpreted_as_three_actor': False, 'strict_proof_recomputed_by_this_reader': False}


def make_compatibility(directory, successor_record):
    import resum_grpo_training_native_value_v6 as successor
    directory, successor_record = Path(directory).resolve(strict=True), Path(successor_record).resolve(strict=True)
    source.require(directory.is_relative_to(source.LAB / 'experiments') and successor_record == successor.SOURCE_RECORD,
        'Exact immutable original export and sealed V6 source candidate required')
    packet = source.load(successor_record)
    source.require(packet['kind'] == 'PP1_three_actor_K6_v1_CPU_candidate'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False, 'CPU candidate only; no runtime qualification')
    for relative, digest in packet['source_sha256'].items():
        source.require(source.sha(source.ROOT / relative) == digest, 'Successor source changed: ' + relative)
    metadata = source.load(directory / 'training_state.json')
    previous = original_learner(metadata['contract']['kind'])
    previous.configure_policy_factory(metadata['contract']['policy_factory'])
    successor.configure_policy_factory(metadata['contract']['policy_factory'])
    contract_delta(metadata['contract'], successor.CONTRACT)
    filename, digest = ORIGINAL_PACKETS[metadata['contract']['kind']]
    original_packet = source.LAB / 'reports' / filename
    source.require(source.sha(original_packet) == digest, 'Exact original checkpoint source packet required')
    original_source = source.load(original_packet)['source_sha256']
    for relative, checksum in original_source.items(): source.require(source.sha(source.ROOT / relative) == checksum, 'Original source changed')
    source.require(metadata['contract'] == previous.CONTRACT and metadata['source_sha256'] == original_source,
        'Original complete contract/source identity required')
    reader = previous._same_contract_resume if metadata['contract']['kind'].endswith('v5') else previous.verify_resume
    reader(directory, metadata['policy_version'], metadata['adapter_sha256'], metadata['base_sha256'], '0' * 64)
    return {'schema_version': 1, 'kind': KIND, 'checkpoint': str(directory),
        'training_state_sha256': source.sha(directory / 'training_state.json'),
        'original_source_packet': {'path': str(original_packet), 'sha256': digest},
        'successor_source_packet': {'path': str(successor_record), 'sha256': source.sha(successor_record)},
        'original_contract': metadata['contract'], 'successor_contract': successor.CONTRACT,
        'adapter_sha256': metadata['adapter_sha256'], 'rank_state_sha256': metadata['rank_state_sha256'],
        'updates_completed': metadata['updates_completed'], 'applied_prepared_sha256': metadata['applied_prepared_sha256'],
        'original_native_proof': original_single_proof(metadata), 'checkpoint_files_changed': False,
        'optimizer_steps': 0, 'optimizer_admission': False, 'new_three_actor_native_runtime_qualified': False}


def verify_compatibility(receipt, directory, successor_contract, successor_record):
    receipt = Path(receipt).resolve(strict=True)
    source.require(receipt.is_relative_to(source.LAB / 'experiments'), 'Explicit external ROOT compatibility receipt required')
    expected = make_compatibility(directory, successor_record)
    source.require(source.load(receipt) == expected and expected['successor_contract'] == successor_contract,
        'Original full6 resume bytes, source or explicit contract delta changed')
    return expected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'successor-source', 'output'): parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args(); output = args.output.resolve()
    source.require(output.is_relative_to(source.LAB / 'experiments'), 'Create-only external ROOT receipt required')
    row = make_compatibility(args.checkpoint, args.successor_source)
    with output.open('x') as stream: json.dump(row, stream, indent=2, sort_keys=True); stream.write('\n')
    print(json.dumps({'status': 'CPU_original_full6_compatibility_written_no_state_changes', 'path': str(output),
        'sha256': source.sha(output), 'optimizer_steps': 0}))
