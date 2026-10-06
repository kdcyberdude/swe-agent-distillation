"""Read the immutable, completely joined actor93 episode00 CPU snapshot."""
import json
from pathlib import Path

import k6_matched_cast_serial_input_binding_v1 as binding
import genuine_episode_world3_replay_v1 as cases

ROOT, LAB = binding.ROOT, binding.LAB
require, pinned, sha = cases.require, cases.pinned, cases.digest


def validate_complete_episode_evidence(spec, pins):
    path = pinned(spec['path'], pins)
    require(path == LAB / 'experiments/MATCHEDCASTEPISODE00CPU1/episode00_evidence_v1.json'
        and sha(path) == spec['sha256'], 'actual immutable fresh93 episode snapshot required')
    pinned(__file__, pins)
    snapshot = json.loads(path.read_text())
    expected = {'schema_version': 1, 'kind': 'real5_matched_cast_complete_episode_CPU_snapshot_v1',
        'origin': 'completed_actual_actor93_episode', 'synthetic': False, 'task_number': 5,
        'instance_id': 'fastapi_14301', 'attempt_index': 0, 'seed': 2026092900,
        'actor_arithmetic_candidate': 'QATSERVICEV93_emulate_precision_casts_true',
        'genuine_K6_group_qualified': False, 'numerical_actor_qualification': False,
        'optimizer_admission': False, 'CUDA_initialized': False}
    require(all(snapshot.get(key) == value for key, value in expected.items()), 'complete episode diagnostic scope differs')
    for relative, digest in snapshot['source_sha256'].items():
        require(pins.get(relative) == digest, 'completed episode source missing from root manifest')
        pinned(ROOT / relative, pins)
    _, parent = binding.linked_json(snapshot['collection_parent_manifest'], pins)
    require(parent.get('root_launch_authorized') is True and parent.get('optimizer_admission') is False
        and parent.get('requires_entirely_fresh_group') is True
        and parent.get('actor_arithmetic_candidate') == snapshot['actor_arithmetic_candidate']
        and parent.get('original_service_owner') == snapshot['original_service_owner']
        and parent.get('service_unit') == binding.collector.launcher.UNIT,
        'fresh93 original collection parent differs')
    _, selected = binding.linked_json(snapshot['selected_admission_snapshot'], pins)
    require(all(selected['observed_live'].get(key)
        == selected['selected'].get('control_group' if key == 'cgroup' else key) == value
        for key, value in snapshot['original_service_owner'].items())
        and selected['observed_live'].get('unit') == binding.collector.launcher.UNIT,
        'complete episode selected actor93 owner differs')
    directory = Path(snapshot['run_dir'])
    require(directory == LAB / 'experiments' / binding.collector.EXPERIMENT / 'group/attempt_00_seed_2026092900',
        'foreign or recovered episode directory')
    receipt = snapshot['completed_receipt']
    require(receipt.get('run_dir') == str(directory) and receipt.get('attempt_index') == 0
        and receipt.get('seed') == 2026092900 and receipt.get('status') == 'complete'
        and receipt.get('docker_cleanup', {}).get('reconciled') is True
        and receipt.get('service_before') == receipt.get('service_after')
        and all(receipt['service_before'].get(key) == value for key,value in snapshot['original_service_owner'].items()),
        'actual complete episode receipt or actor93 source differs')
    result, calls, _, _, _, _ = binding.joined_segments(directory, receipt, pins)
    require(sha(pinned(directory / 'result.json', pins)) == snapshot['result_sha256']
        and result['model_revision'] == snapshot['captured_actor_checkpoint_revision']
        and result['verification']['resolved'] is snapshot['external_reward_resolved']
        and result['elapsed_seconds'] == snapshot['elapsed_seconds']
        and result['server_config_sha256'] == parent['server_config_sha256'], 'actual result or captured revision differs')
    join_path, joined = binding.linked_json(snapshot['complete_capture_join'], pins)
    require(join_path == directory / 'complete_capture_join_v2.json', 'episode all-call join differs')
    learning = {row['segment_index']: row for row in joined['joins'] if row['learning_actions']}
    rows = [cases.segment_case(call, learning[index], rollout_id=result['rollout_id'], seed=2026092900,
        checkpoint=result['model_revision'], task_id='fastapi_14301') for index, call in enumerate(calls)]
    require(rows == snapshot['cases'] and len(rows) == snapshot['calls']
        and sum(len(row['generated']) for row in rows) == snapshot['sampled_actions']
        and max(len(row['prompt']) + len(row['generated']) for row in rows) == snapshot['max_combined_tokens'],
        'all completed episode action cases or counts differ')
    return snapshot, rows
