"""Prepare one complete, entirely fresh actor93 K6 group without an update."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import k6_recovery_serial_input_binding_v1 as frozen
import real5_matched_cast_group_entry_v1 as collector

ROOT, LAB, BASE_SHA, MODEL, SEEDS = frozen.ROOT, frozen.LAB, frozen.BASE_SHA, frozen.MODEL, frozen.SEEDS
require, pinned, linked_json = frozen.require, frozen.pinned, frozen.linked_json
write = frozen.write


def validate_group_shape(ledger, group, owner):
    require(ledger.get('schema_version') == 1 and ledger.get('status') == 'complete'
        and ledger.get('task_number') == 5 and ledger.get('task', {}).get('instance_id') == 'fastapi_14301'
        and ledger.get('seeds') == SEEDS and ledger.get('retry_limit') == 0
        and ledger.get('episode_timeout_seconds') == 900 and ledger.get('group_wall_seconds_max') == 6000,
        'complete fresh actor93 K6 ledger required')
    episodes = ledger.get('attempts')
    require(isinstance(episodes, list) and len(episodes) == 6
        and [row.get('attempt_index') for row in episodes] == list(range(6))
        and [row.get('seed') for row in episodes] == SEEDS, 'exact six ordered attempts and seeds required')
    initial = episodes[0].get('service_before')
    for index, episode in enumerate(episodes):
        require(Path(episode['run_dir']).resolve() == group / f'attempt_{index:02d}_seed_{SEEDS[index]}'
            and episode.get('status') == 'complete' and episode.get('optimizer_admission') is False
            and episode.get('complete_worker_native_HTTP_segment_join_verified') is True
            and episode.get('docker_cleanup', {}).get('reconciled') is True
            and episode.get('service_before') == episode.get('service_after') == initial
            and all(initial.get(key) == value for key, value in owner.items()),
            'foreign episode, incomplete capture or actor93 owner drift')
    require(len({row.get('rollout_id') for row in episodes}) == 6
        and all(row.get('rollout_id') for row in episodes)
        and len({tuple(row.get(key) for key in ('grader_version', 'grader_image_id')) for row in episodes}) == 1
        and all(episodes[0].get(key) for key in ('grader_version', 'grader_image_id')),
        'duplicate rollout or external grader drift')
    return episodes


def joined_segments(directory, episode, pins):
    require(Path(episode['complete_capture_join_path']) == directory / 'complete_capture_join_v2.json',
        'fresh episode requires its own v2 all-call join')
    joined = frozen.recovery.read_json(pinned(episode['complete_capture_join_path'], pins))
    require('immutable_recovery_baseline' not in joined, 'old recovery capture cannot enter actor93 group')
    for link in frozen.recovery.previous.joined_links(joined):
        path = Path(link['path']).resolve()
        require(collector.launcher.ARTIFACT in path.parents or directory in path.parents,
            'capture source outside the fresh actor93 or episode namespace')
    return frozen.joined_segments(directory, episode, pins)


def collect(path):
    path = Path(path).resolve()
    manifest = frozen.recovery.read_json(path)
    require(LAB / 'experiments' in path.parents
        and manifest.get('kind') == 'real5_K6_matched_cast_serial_input_parent_manifest_v1'
        and manifest.get('root_preparation_authorized') is True and manifest.get('optimizer_admission') is False,
        'explicit root read-only actor93 preparation authority required')
    pins = manifest['source_sha256']
    for relative in pins:
        pinned(ROOT / relative, pins)
    for source in (__file__, frozen.__file__, frozen.capture.__file__, collector.__file__,
                   ROOT / 'benchmarks/resum_training.py', ROOT / 'benchmarks/resum_context.py'):
        pinned(source, pins)
    learner_source = LAB / 'reports/qat_recomputed_serial_update_v9_cpu_candidate.json'
    learner_pins = frozen.recovery.read_json(pinned(learner_source, pins))['source_sha256']
    require(all(pins.get(relative) == sha for relative, sha in learner_pins.items()),
        'unchanged rank32 learner input validator source scope missing or changed')
    _, parent = linked_json(manifest['collection_parent_manifest'], pins)
    require(parent.get('kind') == 'real5_K6_capture_parent_manifest_v3'
        and parent.get('root_launch_authorized') is True and parent.get('optimizer_admission') is False
        and parent.get('actor_arithmetic_candidate') == 'QATSERVICEV93_emulate_precision_casts_true'
        and parent.get('requires_entirely_fresh_group') is True
        and parent.get('service_unit') == collector.launcher.UNIT
        and parent.get('server_config') == str(collector.launcher.ARTIFACT / 'server_config.json')
        and not any(key in parent for key in ('recovered_completion_snapshot', 'immutable_recovery_baseline')),
        'fresh matched-cast collection authority and actor93 namespace required')
    for relative, sha in parent['source_sha256'].items():
        require(pins.get(str((LAB / relative).relative_to(ROOT))) == sha, 'actual collector source changed')
    for relative, sha in parent['repository_source_sha256'].items():
        require(pins.get(relative) == sha, 'actual actor runner source changed')
    group = Path(parent['group_dir']).resolve()
    require(group == LAB / 'experiments' / collector.EXPERIMENT / 'group', 'foreign capture group')
    ledger_path, ledger = linked_json(manifest['group_ledger'], pins)
    require(ledger_path == group / 'group_real5_v1.json', 'fresh group ledger path differs')
    binding_path, binding = linked_json(manifest['collection_binding'], pins)
    require(binding_path == group / 'collection_binding_matched_cast_v1.json'
        and binding.get('kind') == 'real5_K6_matched_cast_collection_binding_v1'
        and binding.get('status') == 'complete' and binding.get('optimizer_admission') is False
        and binding.get('parent_manifest_sha256') == manifest['collection_parent_manifest']['sha256']
        and binding.get('entirely_fresh_group_no_recovery') is True
        and binding.get('actor_arithmetic_candidate') == parent['actor_arithmetic_candidate']
        and binding.get('original_service_owner') == parent['original_service_owner'],
        'complete entirely fresh collection source binding required')
    episodes = validate_group_shape(ledger, group, parent['original_service_owner'])
    config = frozen.recovery.read_json(pinned(parent['server_config'], pins))
    require(frozen.recovery.digest(parent['server_config']) == parent['server_config_sha256']
        and config.get('argv') == collector.launcher.argv()
        and config.get('strict_training_capture_enabled') is True, 'actual matched-cast actor configuration differs')
    hash_path, proof = linked_json(manifest['checkpoint_full_hash_proof'], pins)
    stat = (ROOT / proof['model_path']).stat()
    require(proof.get('actual_full_sha256') == BASE_SHA
        and (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        == tuple(proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns')),
        'original full checkpoint identity changed')
    archive = ROOT / 'data/snapshots/fastapi_14301.tgz'
    require(frozen.capture.sha256(pinned(archive, pins)) == ledger['snapshot_sha256']
        and frozen.capture.snapshot_head(archive) == ledger['snapshot_head']
        and frozen.recovery.read_json(pinned(ROOT / 'benchmarks/task_ids.json', pins))[4] == 'fastapi_14301',
        'canonical task or prepared snapshot differs')
    records, details, seen_native, seen_external, revisions = [], {}, set(), set(), set()
    for episode in episodes:
        directory = Path(episode['run_dir']).resolve()
        result, calls, segments, detail, native, external = joined_segments(directory, episode, pins)
        require(result.get('server_config_sha256') == ledger['server_config_sha256'] == parent['server_config_sha256']
            and frozen.recovery.digest(pinned(directory / 'server_config.json', pins)) == ledger['server_config_sha256']
            and result['snapshot_head'] == ledger['snapshot_head']
            and result['base_commit'] == ledger['task']['base_commit'], 'single policy/snapshot/config across K6 required')
        require(not seen_native.intersection(native) and not seen_external.intersection(external),
            'native or external request reused across episodes')
        seen_native.update(native)
        seen_external.update(external)
        revisions.add(result['model_revision'])
        record = {'task_id': 'fastapi_14301', 'rollout_id': result['rollout_id'], 'policy_version': 'base',
            'policy_base': MODEL, 'policy_precision': 'quantized', 'policy_checkpoint': result['model_revision'],
            'base_checkpoint_sha256': BASE_SHA, 'reward': float(result['verification']['resolved']),
            'reward_source': 'grader:' + result['grader_version'] + ':' + result['grader_image_id'],
            'segments': segments, 'request_token_counts': [{'input_tokens': len(call['prompt_token_ids']),
                'output_tokens': len(call['completion_token_ids'])} for call in calls]}
        records.append(record)
        details[record['rollout_id']] = detail
    require(len(revisions) == 1 and sum(len(row['segments']) for row in records) <= 256,
        'one immutable actor revision and bounded segment count required')
    payload = (json.dumps(records, indent=2, allow_nan=False) + '\n').encode()
    mean = sum(row['reward'] for row in records) / 6
    variance = sum((row['reward'] - mean) ** 2 for row in records) / 6
    provenance = {'schema_version': 1, 'kind': 'qat_recomputed_serial_preparation_v1',
        'source_model_sha256': BASE_SHA, 'task_id': 'fastapi_14301', 'task_number': 5,
        'snapshot_sha256': ledger['snapshot_sha256'], 'snapshot_head': ledger['snapshot_head'],
        'output_sha256': hashlib.sha256(payload).hexdigest(), 'learner_compatible': True,
        'source_hashes': {str(ROOT / relative): sha for relative, sha in pins.items()},
        'verified_episode_sources': [{'run_dir': episode['run_dir']} for episode in episodes],
        'capture_group_kind': 'real5_K6_matched_cast_collection_v1',
        'collection_manifest': {'path': str(path), 'sha256': frozen.recovery.digest(path)},
        'checkpoint_full_hash_proof': {'path': str(hash_path), 'sha256': frozen.recovery.digest(hash_path)},
        'captured_actor_checkpoint_revision': next(iter(revisions)), 'summary_checkpoint': next(iter(revisions)),
        'actor_arithmetic_candidate': parent['actor_arithmetic_candidate'],
        'compaction_details_by_rollout': details, 'reward_variance': variance,
        'informative_update': variance > 0, 'optimizer_admission': False, 'actor_numerical_qualified': False,
        'qualification_scope': 'Fresh genuine actor93 K6 capture/schema only; unchanged all-action numerical gate and root execution admission still required.'}
    provenance['source_hashes'][str(path)] = frozen.recovery.digest(path)
    import qat_recomputed_serial_update_v9 as learner
    with tempfile.TemporaryDirectory() as temporary:
        trial = Path(temporary) / 'prepared_rollouts.json'
        trial.write_bytes(payload)
        learner.validate_rollouts(trial, 'base', BASE_SHA, 32768)
    return records, provenance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    require(args.check_only or args.output is not None, 'fresh output or check-only required')
    records, proof = collect(args.manifest)
    if not args.check_only:
        write(args.output, records, proof)
    print(json.dumps({'rollouts': len(records), 'rewards': [row['reward'] for row in records],
        'informative_update': proof['informative_update'], 'optimizer_admission': False,
        'CUDA_initialized': False, 'written': not args.check_only}))
