"""CPU-only explicit V4 checkpoint compatibility; original bytes are immutable."""
import argparse
import json
from pathlib import Path

import resum_grpo_training_native_value_v4 as frozen
import native_current_density_probe_v1 as source
import fresh_grounded_K6_common_v1 as pp3

V4_SOURCE_SHA = '4f37115d9d47a1bac46a7eea40108d6d56ca47fb8e586c06221f49e1d3ee5a93'
KIND = 'native_value_V4_to_V5_PP1_resume_compatibility_v1'


def contract_delta(old, new):
    expected = {**old, 'kind': 'resum_grpo_training_native_value_v5',
        'native_current_policy_witness': 'explicit_PP3_all3_or_PP1_all60_selected_nonzero_adapter_bytes',
        'native_policy_binding_schemas': [1, 2]}
    if old.get('kind') != 'resum_grpo_training_native_value_v4' or new != expected:
        raise ValueError('Only explicit policy proof geometry/source namespace changes are compatible')


def original_pp3_proof(metadata):
    runtime = metadata['runtime_contract']
    link = {'path': runtime['native_current_values_path'], 'sha256': runtime['native_current_values_sha256']}
    native = source.checked(link)
    binding = pp3.validate_binding(native['binding'])
    group = source.checked(native['complete_group_binding'])
    if (native.get('kind') != 'resum_native_current_action_values_v1' or native.get('status') != 'complete'
        or native.get('policy_version') != runtime['policy_version']
        or native.get('policy_checkpoint') != binding['policy']['checkpoint']
        or native.get('base_checkpoint_sha256') != metadata['base_sha256']
        or native.get('prepared_rollouts_sha256') != runtime['prepared_sha256']
        or runtime['prepared_sha256'] != metadata['applied_prepared_sha256'][-1]
        or runtime['next_policy_version'] != metadata['policy_version']
        or any(runtime.get(key) != value for key, value in metadata['contract'].items())
        or native.get('density_basis') != frozen.HEAD_MODE
        or native.get('current_density_independently_recomputed') is not True
        or native.get('original_behavior_scores_replaced') is not False
        or native.get('optimizer_steps_during_native_collection') != 0
        or binding['schema_version'] != 1 or 'native_policy_geometry' in binding
        or binding['policy']['version'] != group['policy_version']
        or binding['policy']['checkpoint'] != group['checkpoint_id']
        or group['planned_rollouts'] != 6 or len(group['episodes']) != 6
        or len(native['cases']) != len(group['all_agent_cases'])
        or len(native['cases']) != runtime['acting_calls']
        or group['total_raw_agent_calls'] != runtime['acting_calls']
        or group['total_raw_agent_actions'] != runtime['action_tokens']
        or any(item['density_mode'] != frozen.HEAD_MODE or
            (item['rollout_id'], item['episode_segment_index']) != (case['rollout_id'], case['episode_segment_index'])
            for item, case in zip(native['cases'], group['all_agent_cases']))):
        raise ValueError('Every original PP3 call/action/unchanged proof must remain bound to checkpoint1')
    return {'native_current_values': link, 'complete_group_binding': native['complete_group_binding'],
        'binding_schema_version': 1, 'acting_pp_ranks': [0, 1, 2],
        'original_calls': runtime['acting_calls'], 'original_actions': runtime['action_tokens'],
        'original_PP3_proof_reinterpreted_as_PP1': False, 'strict_proof_recomputed_by_this_compatibility_reader': False}


def metadata_gate(directory, successor_contract):
    directory = Path(directory).resolve(strict=True)
    source.require(directory.is_relative_to(source.LAB / 'experiments') and not directory.is_symlink(),
        'Exact immutable published checkpoint in lab experiments required')
    source.require(source.sha(frozen.SOURCE_RECORD) == V4_SOURCE_SHA, 'Frozen V4 source packet changed')
    packet = source.load(frozen.SOURCE_RECORD)
    for relative, digest in packet['source_sha256'].items():
        source.require(source.sha(source.ROOT / relative) == digest, 'Frozen checkpoint source changed: ' + relative)
    metadata = source.load(directory / 'training_state.json')
    contract_delta(metadata['contract'], successor_contract)
    frozen.configure_policy_factory(metadata['contract']['policy_factory'])
    source.require(metadata['contract'] == frozen.CONTRACT and metadata['source_sha256'] == packet['source_sha256'],
        'Original complete V4 contract and source identity required')
    frozen.verify_resume(directory, metadata['policy_version'], metadata['adapter_sha256'], metadata['base_sha256'], '0' * 64)
    return metadata


def make_compatibility(directory, successor_record):
    import resum_grpo_training_native_value_v5 as successor
    successor_record = Path(successor_record).resolve(strict=True)
    source.require(successor_record == successor.SOURCE_RECORD, 'Exact sealed V5 source packet required')
    packet = source.load(successor_record)
    source.require(packet['kind'] == 'resum_grpo_training_native_value_v5_PP1_CPU_candidate'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
        'Sealed CPU source candidate required; this is not GPU admission')
    for relative, digest in packet['source_sha256'].items():
        source.require(source.sha(source.ROOT / relative) == digest, 'Successor source changed: ' + relative)
    directory = Path(directory).resolve(strict=True)
    metadata = source.load(directory / 'training_state.json')
    successor.configure_policy_factory(metadata['contract']['policy_factory'])
    metadata = metadata_gate(directory, successor.CONTRACT)
    return {'schema_version': 1, 'kind': KIND, 'checkpoint': str(directory),
        'training_state_sha256': source.sha(directory / 'training_state.json'),
        'V4_source_packet_sha256': V4_SOURCE_SHA,
        'successor_source_packet': {'path': str(successor_record), 'sha256': source.sha(successor_record)},
        'original_contract': metadata['contract'], 'successor_contract': successor.CONTRACT,
        'adapter_sha256': metadata['adapter_sha256'], 'rank_state_sha256': metadata['rank_state_sha256'],
        'updates_completed': metadata['updates_completed'], 'applied_prepared_sha256': metadata['applied_prepared_sha256'],
        'original_PP3_proof': original_pp3_proof(metadata), 'checkpoint_files_changed': False,
        'optimizer_steps': 0, 'optimizer_admission': False, 'new_PP1_native_runtime_qualified': False}


def verify_compatibility(receipt, directory, successor_contract, successor_record):
    receipt, directory, successor_record = Path(receipt).resolve(), Path(directory).resolve(), Path(successor_record).resolve()
    source.require(receipt.is_relative_to(source.LAB / 'experiments'), 'Exact external root compatibility receipt required')
    row = source.load(receipt)
    expected = make_compatibility(directory, successor_record)
    source.require(row == expected and row['successor_contract'] == successor_contract,
        'Checkpoint compatibility receipt, bytes, source or allowed contract delta changed')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--successor-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    source.require(output.is_relative_to(source.LAB / 'experiments'), 'Root-supplied create-only compatibility output required')
    row = make_compatibility(args.checkpoint, args.successor_source)
    with output.open('x') as stream:
        json.dump(row, stream, indent=2, sort_keys=True); stream.write('\n')
    print(json.dumps({'status': 'CPU_V4_checkpoint_compatibility_written_no_state_changes',
        'path': str(output), 'sha256': source.sha(output), 'optimizer_steps': 0}))


if __name__ == '__main__': main()
