"""Prepare the genuine recovered K6 group for serialupdate9; no optimizer admission."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import shutil

import genuine_episode_world3_replay_v3 as recovery
import prepare_qat_rollouts as capture

ROOT, LAB = recovery.ROOT, recovery.LAB
BASE_SHA = recovery.previous.previous.CHECKPOINT_SHA
require, pinned, linked_json = recovery.require, recovery.pinned, recovery.linked_json
MODEL = recovery.previous.previous.MODEL
SEEDS = list(range(2026092900, 2026092906))


def validate_group_shape(ledger, group, original_directory):
    require(ledger.get('kind') == 'real5_K6_capture_recovery_group_v1'
        and ledger.get('status') == 'complete' and ledger.get('task_number') == 5
        and ledger.get('task', {}).get('instance_id') == 'fastapi_14301'
        and ledger.get('seeds') == SEEDS and ledger.get('retry_limit') == 0
        and ledger.get('optimizer_admission') is False and ledger.get('numerical_actor_qualification') is False,
        'a complete genuine recovered K6 ledger is required')
    episodes = ledger.get('attempts')
    require(isinstance(episodes, list) and len(episodes) == 6
        and [episode.get('attempt_index') for episode in episodes] == list(range(6))
        and [episode.get('seed') for episode in episodes] == SEEDS, 'fixed six original attempts/seeds required')
    for index, episode in enumerate(episodes):
        expected = original_directory if index == 0 else group / f'attempt_{index:02d}_seed_{SEEDS[index]}'
        require(Path(episode['run_dir']).resolve() == expected.resolve()
            and episode.get('status') == 'complete'
            and episode.get('complete_worker_native_HTTP_segment_join_verified') is True
            and episode.get('optimizer_admission') is False
            and episode.get('docker_cleanup', {}).get('reconciled') is True
            and episode.get('service_before') == episode.get('service_after'), 'incomplete episode or altered original path/service')
    require(len({episode.get('rollout_id') for episode in episodes}) == 6
        and all(episode.get('rollout_id') for episode in episodes)
        and len({tuple(episode[key] for key in ('grader_version', 'grader_image_id')) for episode in episodes}) == 1,
        'duplicate episodes or external grader drift')
    return episodes


def joined_segments(directory, episode, pins):
    result = recovery.read_json(pinned(directory / 'result.json', pins))
    require(result.get('status') == 'complete' and result.get('instance_id') == 'fastapi_14301'
        and result.get('model') == result.get('policy_base') == result.get('served_model_alias') == MODEL
        and result.get('policy_version') == 'base' and result.get('summary_model_alias') == MODEL
        and result.get('policy_checkpoint') == result.get('model_revision')
        and result.get('rollout_id') == episode.get('rollout_id')
        and result.get('harness') == 'mini-swe-agent' and result.get('history_mode') == 'summary'
        and result.get('prior_attempt_path') is None and result.get('context_window') == 32768
        and result.get('max_output_tokens_per_call') == 2048
        and result.get('sampling') == {'temperature': 1.0, 'top_p': 1.0, 'seed': episode['seed']}
        and result.get('capture_training_data') is True, 'actual base actor or fresh episode identity differs')
    require(type(result.get('verification', {}).get('resolved')) is bool
        and result['verification']['resolved'] is episode.get('resolved')
        and all(result.get(key) == episode.get(key) and result.get(key) for key in
            ('model_revision', 'snapshot_head', 'grader_version', 'grader_image_id', 'started_at', 'finished_at')),
        'complete binary external reward/provenance differs')
    join_path = pinned(episode['complete_capture_join_path'], pins)
    require(recovery.digest(join_path) == episode['complete_capture_join_sha256'], 'completed join changed')
    if episode['attempt_index']:
        require(join_path == directory / 'complete_capture_join_v2.json', 'fresh episode join path differs')
    joined = recovery.read_json(join_path)
    require(all(joined.get(key) == value for key, value in {'schema_version': 2,
        'kind': 'real5_complete_capture_join_v2', 'status': 'pass', 'origin': 'live_receipts',
        'synthetic': False, 'optimizer_admission': False, 'rollout_id': result['rollout_id']}.items()),
        'genuine complete v2 all-call join required')
    for link in recovery.previous.joined_links(joined):
        path = pinned(link['path'], pins)
        require(LAB in path.parents and recovery.digest(path) == link['sha256'], 'joined capture source changed')
    for name, key in [('actual_http_calls.jsonl', 'actual_http_calls_sha256'),
                      ('actual_tokenizer_calls_v2.jsonl', 'actual_tokenizer_calls_sha256')]:
        require(recovery.digest(pinned(directory / name, pins)) == joined[key], 'actual HTTP/tokenizer source differs')
    calls = recovery.previous.read_jsonl(pinned(directory / 'training_calls.jsonl', pins))
    require(calls and len(calls) == result.get('model_calls') == episode.get('calls')
        and [call.get('segment_index') for call in calls] == list(range(len(calls))), 'full episode call capture is incomplete')
    learning = [join for join in joined['joins'] if join.get('learning_actions') is True]
    require(len(learning) == len(calls) and {join.get('segment_index') for join in learning}
        == set(range(len(calls))), 'learning joins missing or duplicated')
    by_segment = {join['segment_index']: join for join in learning}
    for index, call in enumerate(calls):
        recovery.previous.segment_case(call, by_segment[index], rollout_id=result['rollout_id'],
            seed=episode['seed'], checkpoint=result['model_revision'], task_id='fastapi_14301')
    for join in joined['joins']:
        require(len(join.get('all_pp', [])) == 3 and {row.get('pp_rank') for row in join['all_pp']} == {0, 1, 2}
            and join.get('worker') and join.get('native_terminal'), 'all-PP/native/worker capture missing')
        if join.get('learning_actions') is False:
            require(join.get('request_kind') == 'frozen_compactor', 'unknown nonlearning capture')
    requests = capture.jsonl(pinned(directory / 'context_requests.jsonl', pins))
    events_path = directory / 'context_events.jsonl'
    events = capture.jsonl(pinned(events_path, pins)) if events_path.exists() else []
    trajectory = recovery.read_json(pinned(directory / 'trajectory.json', pins))
    detail = {}
    segments = capture.segments_from_capture(requests, calls, events, result['model_revision'],
        task_id='fastapi_14301', rollout_id=result['rollout_id'], summary_checkpoint=result['model_revision'],
        input_cap=30720, output_cap=2048, context=32768, detail_out=detail,
        trajectory_messages=trajectory['messages'])
    require(len(segments) == len(calls) and all(sum(segment['action_mask']) == len(call['completion_token_ids'])
        for segment, call in zip(segments, calls)), 'sampled reasoning/tool/stop actions were dropped')
    native = [join['result']['native_request_id'] for join in joined['joins']]
    external = [join['result']['external_request_id'] for join in joined['joins']]
    require(len(set(native)) == len(native) and len(set(external)) == len(external), 'request IDs reused')
    return result, calls, segments, detail, native, external


def collect(path):
    path = Path(path).resolve()
    manifest = recovery.read_json(path)
    require(LAB / 'experiments' in path.parents
        and manifest.get('kind') == 'real5_K6_recovery_serial_input_parent_manifest_v1'
        and manifest.get('root_preparation_authorized') is True and manifest.get('optimizer_admission') is False,
        'explicit root read-only preparation authority required')
    pins = manifest['source_sha256']
    for relative in pins:
        pinned(ROOT / relative, pins)
    for source in (__file__, capture.__file__, ROOT / 'benchmarks/resum_training.py',
                   ROOT / 'benchmarks/resum_context.py', recovery.__file__,
                   recovery.previous.__file__, recovery.previous.previous.__file__):
        pinned(source, pins)
    learner_source = LAB / 'reports/qat_recomputed_serial_update_v9_cpu_candidate.json'
    learner_pins = recovery.read_json(pinned(learner_source, pins))['source_sha256']
    require(all(pins.get(relative) == sha for relative, sha in learner_pins.items()),
        'unchanged serialupdate9 source scope missing or changed')
    _, parent = linked_json(manifest['recovery_parent_manifest'], pins)
    require(parent.get('kind') == 'real5_K6_capture_recovery_parent_manifest_v1'
        and parent.get('root_launch_authorized') is True and parent.get('optimizer_admission') is False,
        'original recovered collection parent required')
    require(all(pins.get(relative) == sha for relative, sha in parent['source_sha256'].items()),
        'actual recovery controller source scope changed')
    _, snapshot = linked_json(parent['recovered_completion_snapshot'], pins)
    _, original_parent = linked_json(snapshot['original_capture_parent_manifest'], pins)
    recovery.complete_episode({'run_dir': snapshot['completed_receipt']['run_dir'],
        'recovery_snapshot': parent['recovered_completion_snapshot']}, original_parent, pins)
    group = Path(parent['group_dir']).resolve()
    ledger_path, ledger = linked_json(manifest['group_ledger'], pins)
    require(ledger_path == group / 'group_real5_v1.json', 'actual recovery ledger path differs')
    _, binding = linked_json(manifest['collection_binding'], pins)
    require(binding.get('kind') == 'real5_K6_capture_recovery_collection_binding_v1'
        and binding.get('status') == 'complete' and binding.get('optimizer_admission') is False
        and binding.get('parent_manifest_sha256') == manifest['recovery_parent_manifest']['sha256']
        and binding.get('original_failed_ledger_preserved') is True
        and binding.get('original_service_owner') == parent['original_service_owner'], 'complete collection source binding missing')
    episodes = validate_group_shape(ledger, group, Path(snapshot['completed_receipt']['run_dir']))
    hash_path, proof = linked_json(manifest['checkpoint_full_hash_proof'], pins)
    stat = (ROOT / proof['model_path']).stat()
    require(proof.get('actual_full_sha256') == BASE_SHA
        and (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        == tuple(proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns')), 'original full checkpoint identity changed')
    archive = ROOT / 'data/snapshots/fastapi_14301.tgz'
    require(capture.sha256(pinned(archive, pins)) == ledger['snapshot_sha256']
        and capture.snapshot_head(archive) == ledger['snapshot_head']
        and recovery.read_json(pinned(ROOT / 'benchmarks/task_ids.json', pins))[4] == 'fastapi_14301',
        'canonical task or actual prepared snapshot differs')
    records, details, seen_native, seen_external, revisions = [], {}, set(), set(), set()
    for episode in episodes:
        directory = Path(episode['run_dir']).resolve()
        require(episode['service_before'] == snapshot['completed_receipt']['service_after'], 'original actor changed across K6')
        result, calls, segments, detail, native, external = joined_segments(directory, episode, pins)
        require(result.get('server_config_sha256') == ledger['server_config_sha256']
            and recovery.digest(pinned(directory / 'server_config.json', pins)) == ledger['server_config_sha256']
            and result['snapshot_head'] == ledger['snapshot_head']
            and result['base_commit'] == ledger['task']['base_commit'], 'one policy/snapshot/config across K6 required')
        require(not seen_native.intersection(native) and not seen_external.intersection(external), 'request identity reused across episodes')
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
    require(len(revisions) == 1 and sum(len(record['segments']) for record in records) <= 256,
        'one immutable actor revision and bounded segment count required')
    payload = (json.dumps(records, indent=2, allow_nan=False) + '\n').encode()
    mean = sum(record['reward'] for record in records) / 6
    variance = sum((record['reward']-mean)**2 for record in records) / 6
    provenance = {'schema_version': 1, 'kind': 'qat_recomputed_serial_preparation_v1',
        'source_model_sha256': BASE_SHA, 'task_id': 'fastapi_14301', 'task_number': 5,
        'snapshot_sha256': ledger['snapshot_sha256'], 'snapshot_head': ledger['snapshot_head'],
        'output_sha256': hashlib.sha256(payload).hexdigest(), 'learner_compatible': True,
        'source_hashes': {str(ROOT / relative): sha for relative, sha in pins.items()},
        'verified_episode_sources': [{'run_dir': episode['run_dir']} for episode in episodes],
        'capture_group_kind': ledger['kind'], 'collection_manifest': {'path': str(path), 'sha256': recovery.digest(path)},
        'checkpoint_full_hash_proof': {'path': str(hash_path), 'sha256': recovery.digest(hash_path)},
        'captured_actor_checkpoint_revision': next(iter(revisions)), 'summary_checkpoint': next(iter(revisions)),
        'compaction_details_by_rollout': details, 'reward_variance': variance,
        'informative_update': variance > 0, 'optimizer_admission': False,
        'actor_numerical_qualified': False, 'qualification_scope': 'Genuine K6 capture/schema preparation only; unchanged all-action mean<=.02/max<=.1 and root execution admission still required.'}
    provenance['source_hashes'][str(path)] = recovery.digest(path)
    # Use the unchanged actual serial9 schema/budget/partition validator on CPU.
    import qat_recomputed_serial_update_v9 as learner
    with tempfile.TemporaryDirectory() as temporary:
        trial = Path(temporary) / 'prepared_rollouts.json'
        trial.write_bytes(payload)
        learner.validate_rollouts(trial, 'base', BASE_SHA, 32768)
    return records, provenance


def write(output, records, proof):
    output = Path(output).resolve()
    require(LAB / 'experiments' in output.parents, 'publish into a fresh lab preparation directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.'+output.name+'.', dir=output.parent))
    try:
        payload = (json.dumps(records, indent=2, allow_nan=False)+'\n').encode()
        require(hashlib.sha256(payload).hexdigest() == proof['output_sha256'], 'prepared payload changed')
        for name, data in [('prepared_rollouts.json', payload), ('prepared_rollouts_provenance.json',
                          (json.dumps(proof, indent=2, allow_nan=False)+'\n').encode())]:
            with (temporary / name).open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        output.mkdir()
        for path in temporary.iterdir():
            os.link(path, output / path.name)
    finally:
        shutil.rmtree(temporary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    require(args.check_only or args.output is not None, 'fresh --output or --check-only required')
    records, proof = collect(args.manifest)
    if not args.check_only:
        write(args.output, records, proof)
    print(json.dumps({'rollouts': len(records), 'rewards': [record['reward'] for record in records],
        'informative_update': proof['informative_update'], 'optimizer_admission': False,
        'CUDA_initialized': False, 'written': not args.check_only}))
