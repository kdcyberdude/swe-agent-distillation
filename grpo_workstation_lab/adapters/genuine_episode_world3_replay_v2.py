"""Accept an immutable root recovery snapshot; preserve the failed old ledger."""

import argparse
from pathlib import Path
from types import FunctionType

import genuine_episode_world3_replay_v1 as previous

require, digest = previous.require, previous.digest
read_json, read_jsonl = previous.read_json, previous.read_jsonl
pinned, joined_links, segment_case = previous.pinned, previous.joined_links, previous.segment_case
ROOT, LAB = previous.ROOT, previous.LAB


def linked_json(link, pins):
    require(isinstance(link, dict) and set(link) == {'path', 'sha256'}, 'immutable recovery source link required')
    path = pinned(link['path'], pins)
    require(digest(path) == link['sha256'], 'immutable recovery source changed')
    return path, read_json(path)


def complete_episode(spec, capture_parent, pins):
    if 'recovery_snapshot' not in spec:
        return previous.complete_episode(spec, capture_parent, pins)
    snapshot_path, snapshot = linked_json(spec['recovery_snapshot'], pins)
    require(LAB / 'reports' in snapshot_path.parents or LAB / 'experiments' in snapshot_path.parents,
        'root completion snapshot must be in the lab')
    require(all(snapshot.get(key) == value for key, value in {
        'schema_version': 1, 'kind': 'real5_completed_episode_recovery_snapshot_v1',
        'status': 'complete', 'root_authorized_recovery': True, 'synthetic': False,
        'read_only_no_actor_rerun': True, 'optimizer_admission': False,
        'numerical_actor_qualification': False, 'genuine_K6_group_qualified': False,
    }.items()), 'explicit root read-only completion recovery required')
    _, original_parent = linked_json(snapshot['original_capture_parent_manifest'], pins)
    require(original_parent == capture_parent, 'recovered episode capture parent differs')
    _, baseline = linked_json(snapshot['immutable_baseline'], pins)
    require(baseline.get('kind') == 'real5_capture_recovery_immutable_baseline_v1'
        and baseline.get('root_authorized_recovery') is True and baseline.get('source_sha256')
        and all(pins.get(relative) == sha for relative, sha in baseline['source_sha256'].items()),
        'root immutable capture baseline missing or changed')
    ledger_path, ledger = linked_json(snapshot['original_group_ledger'], pins)
    directory = Path(spec['run_dir']).resolve()
    group = Path(capture_parent['group_dir']).resolve()
    require(directory.parent == group and ledger_path == group / 'group_real5_v1.json',
        'historical ledger or recovered episode directory differs')
    failed = snapshot['original_failed_attempt']
    receipt = snapshot['completed_receipt']
    index, seed = failed.get('attempt_index'), failed.get('seed')
    require(type(index) is int and 0 <= index < 6 and seed == 2026092900 + index
        and failed.get('status') == 'invalid' and failed.get('error') == 'HTTP/native terminal reason mismatch'
        and directory.name == f'attempt_{index:02d}_seed_{seed}' and failed.get('run_dir') == str(directory)
        and [row for row in ledger.get('attempts', []) if row.get('attempt_index') == index] == [failed],
        'exact failed historical attempt is not preserved')
    for key in ('attempt_index', 'seed', 'run_dir', 'command', 'service_before', 'service_after', 'docker_cleanup'):
        require(receipt.get(key) == failed.get(key), 'recovery changed original execution identity')
    require(receipt.get('status') == 'complete' and receipt.get('optimizer_admission') is False
        and receipt.get('complete_worker_native_HTTP_segment_join_verified') is True
        and receipt.get('docker_cleanup', {}).get('reconciled') is True
        and receipt.get('service_before') == receipt.get('service_after'), 'recovered complete episode proof missing')
    before = receipt['service_before']
    require(all(before.get(key) == value for key, value in capture_parent['original_service_owner'].items()),
        'recovered actor differs from original parent owner')
    require(ledger.get('task_number') == capture_parent.get('task_number') == 5
        and ledger.get('task', {}).get('instance_id') == capture_parent.get('instance_id') == 'fastapi_14301',
        'canonical recovered task #5 differs')
    _, validated = linked_json(snapshot['validation_receipt'], pins)
    for key in ('status', 'resolved', 'rollout_id', 'model_revision', 'snapshot_head',
                'grader_version', 'grader_image_id', 'calls', 'started_at', 'finished_at',
                'complete_capture_join_path', 'complete_capture_join_sha256',
                'complete_worker_native_HTTP_segment_join_verified'):
        require(key in validated and receipt.get(key) == validated[key], 'root snapshot differs from actual validation receipt')
    validator_sources = snapshot.get('recovery_validator_source_sha256', {})
    require(validator_sources and all(pins.get(relative) == sha for relative, sha in validator_sources.items()),
        'new recovery validator source pins missing')
    result_path, result = linked_json(snapshot['result'], pins)
    require(result_path == directory / 'result.json' and result.get('status') == 'complete'
        and result.get('rollout_id') == receipt.get('rollout_id')
        and type(receipt.get('resolved')) is bool
        and result.get('verification', {}).get('resolved') is receipt['resolved']
        and result.get('context_window') == 32768 and result.get('capture_training_data') is True
        and result.get('model_calls') == receipt.get('calls'), 'unchanged actual completed result/reward missing')
    require(all(result.get(key) == receipt.get(key) and result.get(key)
        for key in ('model_revision', 'snapshot_head', 'grader_version', 'grader_image_id', 'started_at', 'finished_at'))
        and result.get('policy_checkpoint') == result['model_revision']
        and result.get('base_commit') == ledger['task']['base_commit']
        and result.get('snapshot_head') == ledger['snapshot_head']
        and result.get('server_config_sha256') == ledger['server_config_sha256'] == capture_parent['server_config_sha256']
        and digest(pinned(directory / 'server_config.json', pins)) == result['server_config_sha256'],
        'recovered reward, snapshot, checkpoint, or service provenance differs')
    join_path, joined = linked_json(snapshot['complete_capture_join'], pins)
    require(str(join_path) == receipt.get('complete_capture_join_path')
        and digest(join_path) == receipt.get('complete_capture_join_sha256')
        and joined.get('schema_version') == 2 and joined.get('kind') == 'real5_complete_capture_join_v2'
        and joined.get('status') == 'pass' and joined.get('origin') == 'live_receipts'
        and joined.get('synthetic') is False and joined.get('optimizer_admission') is False
        and joined.get('rollout_id') == result['rollout_id'], 'new genuine all-call join missing')
    for link in joined_links(joined):
        path = pinned(link['path'], pins)
        require(LAB in path.parents and digest(path) == link['sha256']
            and baseline['source_sha256'].get(str(path.relative_to(ROOT))) == link['sha256'],
            'recovered joined source changed or outside original immutable baseline')
    for path in (ledger_path, result_path, directory / 'training_calls.jsonl',
                 directory / 'actual_http_calls.jsonl', directory / 'actual_tokenizer_calls_v2.jsonl'):
        require(baseline['source_sha256'].get(str(path.relative_to(ROOT))) == digest(path),
            'episode source is outside original immutable baseline')
    for filename, key in [('actual_http_calls.jsonl', 'actual_http_calls_sha256'),
                          ('actual_tokenizer_calls_v2.jsonl', 'actual_tokenizer_calls_sha256')]:
        require(digest(pinned(directory / filename, pins)) == joined.get(key), 'actual HTTP/tokenizer provenance differs')
    calls = read_jsonl(pinned(directory / 'training_calls.jsonl', pins))
    require(calls and len(calls) == result['model_calls'] and [row.get('segment_index') for row in calls]
        == list(range(len(calls))), 'partial or duplicate recovered training calls')
    learning = [row for row in joined['joins'] if row.get('learning_actions') is True]
    require(len(learning) == len(calls) and {row.get('segment_index') for row in learning}
        == set(range(len(calls))), 'partial or duplicate recovered learning joins')
    for row in joined['joins']:
        require(len(row.get('all_pp', [])) == 3 and {pair.get('pp_rank') for pair in row['all_pp']} == {0, 1, 2}
            and row.get('worker') and row.get('native_terminal'), 'recovered PP/native/worker proof missing')
        links = [row['native_terminal'], *row['worker'],
                 *(pair.get(key) for pair in row['all_pp'] for key in ('before', 'after'))]
        require(all(isinstance(link, dict) and set(link) == {'path', 'sha256'} for link in links),
            'recovered PP/native/worker source links missing')
    by_segment = {row['segment_index']: row for row in learning}
    cases = [segment_case(call, by_segment[index], rollout_id=result['rollout_id'], seed=seed,
                         checkpoint=result['model_revision'], task_id='fastapi_14301')
             for index, call in enumerate(calls)]
    native = [row['result']['native_request_id'] for row in joined['joins']]
    external = [row['result']['external_request_id'] for row in joined['joins']]
    require(len(set(native)) == len(native) and len(set(external)) == len(external), 'duplicate recovered request IDs')
    return {'rollout_id': result['rollout_id'], 'run_dir': str(directory), 'attempt_index': index,
        'seed': seed, 'reward': int(receipt['resolved']), 'complete_capture_join_sha256': digest(join_path),
        'result_sha256': digest(result_path), 'segments': cases,
        'all_native_request_ids': native, 'all_external_request_ids': external,
        'completion_origin': 'root_read_only_capture_recovery',
        'original_failed_ledger_sha256': digest(ledger_path), 'original_failed_attempt_preserved': True,
        'recovery_snapshot_sha256': digest(snapshot_path), 'validation_receipt_sha256': digest(snapshot['validation_receipt']['path'])}


# The preflight/run bytecode, resource/owner gates and model/scorer are unchanged.
# Only this private completion parser binding adds the explicit recovery mode.
_scope = {**previous.__dict__, 'complete_episode': complete_episode, '__file__': __file__}
_preflight = FunctionType(previous.preflight.__code__, _scope)


def preflight(path):
    manifest = read_json(path)
    pinned(previous.__file__, manifest['source_sha256'])
    return _preflight(path)


run = FunctionType(previous.run.__code__, {**previous.__dict__, 'preflight': preflight})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.manifest)
