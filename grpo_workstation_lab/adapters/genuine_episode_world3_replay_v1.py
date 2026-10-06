"""Replay complete, genuinely joined episodes once; no update or K6 admission."""

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import traceback
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
MODEL = 'gemma-4-31b-it-qat-w4a16-ct'
REFERENCE_MANIFEST = LAB / 'experiments/NATURAL17OPERATIONTRACEWORLD3V1/manifest.json'
HASH_PROOF = LAB / 'experiments/BF16CONTEXT32KBACKWARD2/parent_actual_full_model_hash_v1.json'
CHECKPOINT_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
THRESHOLDS = {'mean_abs': .02, 'max_abs': .1}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pinned(path, pins):
    path = Path(path)
    resolved = path.resolve()
    require(resolved == path.absolute() and ROOT in resolved.parents, 'source path escaped repository or uses symlink')
    relative = str(resolved.relative_to(ROOT))
    require(pins.get(relative) == digest(resolved), f'missing or changed source pin: {relative}')
    return resolved


def joined_links(row):
    if isinstance(row, dict):
        if set(row) == {'path', 'sha256'}:
            yield row
        else:
            for value in row.values():
                yield from joined_links(value)
    elif isinstance(row, list):
        for value in row:
            yield from joined_links(value)


def segment_case(call, join, *, rollout_id, seed, checkpoint, task_id):
    """Preserve every sampled reasoning/tool/stop ID as an action position."""
    require(all(call.get(key) == value for key, value in {
        'rollout_id': rollout_id, 'task_id': task_id, 'request_kind': 'agent',
        'policy_version': 'base', 'policy_base': MODEL, 'policy_precision': 'quantized',
        'served_model': MODEL, 'checkpoint_id': checkpoint, 'training_eligible': True,
    }.items()), 'ineligible, synthetic, or unknown policy source')
    prompt, generated, scores = (call.get(key) for key in
        ('prompt_token_ids', 'completion_token_ids', 'selected_logprobs'))
    require(isinstance(prompt, list) and prompt and isinstance(generated, list) and generated
        and all(type(token) is int and token >= 0 for token in prompt + generated), 'exact token IDs missing')
    require(isinstance(scores, list) and len(scores) == len(generated)
        and all(type(score) in (int, float) and math.isfinite(score) and score <= 0 for score in scores),
        'complete finite raw sampled density missing')
    sampling = call.get('sampling', {})
    cap = sampling.get('max_tokens')
    require(all(sampling.get(key) == value for key, value in
        {'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'seed': seed}.items())
        and type(cap) is int and 0 < cap <= 2048 and len(generated) <= cap
        and len(prompt) <= 30720 and len(prompt) + cap <= 32768, 'combined 32k or sampling budget differs')
    result = join.get('result', {})
    require(join.get('learning_actions') is True and join.get('request_kind') == 'agent'
        and join.get('segment_index') == call.get('segment_index')
        and join.get('prompt_token_ids') == prompt
        and result.get('generated_token_ids') == generated
        and result.get('raw_model_logprobs') == scores
        and result.get('sampled_token_count') == len(generated)
        and result.get('status') == 'complete_neutral_density'
        and result.get('sampling_logprobs') == scores
        and result.get('terminal_token_id') == generated[-1]
        and result.get('external_request_id') == call.get('response', {}).get('id')
        and isinstance(result.get('native_request_id'), str) and result['native_request_id'],
        'complete worker/native/HTTP/segment join differs')
    return {'segment_index': call['segment_index'], 'prompt': prompt, 'generated': generated,
        'action_positions': list(range(len(prompt), len(prompt) + len(generated))),
        'server_scores': scores, 'native_request_id': result['native_request_id'],
        'external_request_id': result['external_request_id'],
        'native_finish_reason': result.get('finish_reason'), 'http_finish_reason': result.get('http_finish_reason'),
        'stop_reason': result.get('stop_reason')}


def complete_episode(spec, capture_parent, pins):
    directory = Path(spec['run_dir']).resolve()
    group = Path(capture_parent['group_dir']).resolve()
    require(directory.parent == group and LAB / 'experiments' in directory.parents, 'unknown episode directory')
    ledger = read_json(group / 'group_real5_v1.json')
    receipt = spec['completed_receipt']
    index, seed = receipt.get('attempt_index'), receipt.get('seed')
    require(type(index) is int and 0 <= index < 6 and seed == 2026092900 + index
        and directory.name == f'attempt_{index:02d}_seed_{seed}', 'attempt index or seed differs')
    matches = [entry for entry in ledger.get('attempts', []) if entry.get('attempt_index') == index]
    require(matches == [receipt] and receipt.get('status') == 'complete'
        and receipt.get('complete_worker_native_HTTP_segment_join_verified') is True
        and receipt.get('optimizer_admission') is False
        and receipt.get('docker_cleanup', {}).get('reconciled') is True
        and receipt.get('service_before') == receipt.get('service_after'), 'controller episode is incomplete or changed')
    require(ledger.get('task_number') == capture_parent.get('task_number') == 5
        and ledger.get('task', {}).get('instance_id') == capture_parent.get('instance_id') == 'fastapi_14301',
        'canonical task #5 differs')
    result = read_json(pinned(directory / 'result.json', pins))
    require(result.get('status') == 'complete' and result.get('rollout_id') == receipt.get('rollout_id')
        and result.get('verification', {}).get('resolved') is receipt.get('resolved')
        and type(receipt.get('resolved')) is bool and result.get('context_window') == 32768
        and result.get('model_calls') == receipt.get('calls') and result.get('capture_training_data') is True,
        'complete external reward or full episode capture missing')
    require(all(result.get(key) == receipt.get(key) and result.get(key)
        for key in ('model_revision', 'snapshot_head', 'grader_version', 'grader_image_id', 'started_at', 'finished_at'))
        and result.get('policy_checkpoint') == result['model_revision']
        and result.get('base_commit') == ledger['task']['base_commit']
        and result.get('snapshot_head') == ledger['snapshot_head']
        and result.get('server_config_sha256') == ledger['server_config_sha256'] == capture_parent['server_config_sha256']
        and digest(pinned(directory / 'server_config.json', pins)) == result['server_config_sha256'],
        'reward, snapshot, checkpoint, or service provenance differs')
    join_path = pinned(directory / 'complete_capture_join_v1.json', pins)
    joined = read_json(join_path)
    require(str(join_path) == receipt.get('complete_capture_join_path')
        and digest(join_path) == receipt.get('complete_capture_join_sha256')
        and all(joined.get(key) == value for key, value in {'schema_version': 1,
            'kind': 'real5_complete_capture_join_v1', 'origin': 'live_receipts', 'status': 'pass',
            'synthetic': False, 'rollout_id': result['rollout_id'], 'optimizer_admission': False}.items()),
        'genuine complete all-call join missing')
    for link in joined_links(joined):
        path = pinned(link['path'], pins)
        require(LAB in path.parents and digest(path) == link['sha256'], 'joined evidence changed')
    for filename, key in [('actual_http_calls.jsonl', 'actual_http_calls_sha256'),
                          ('actual_tokenizer_calls_v2.jsonl', 'actual_tokenizer_calls_sha256')]:
        require(digest(pinned(directory / filename, pins)) == joined.get(key), 'actual HTTP/tokenizer provenance differs')
    calls = read_jsonl(pinned(directory / 'training_calls.jsonl', pins))
    require(calls and len(calls) == result['model_calls'] and [row.get('segment_index') for row in calls]
        == list(range(len(calls))), 'partial or duplicate training segments')
    learning = [row for row in joined['joins'] if row.get('learning_actions') is True]
    require(len(learning) == len(calls) and {row.get('segment_index') for row in learning}
        == set(range(len(calls))), 'partial or duplicate learning joins')
    by_segment = {row['segment_index']: row for row in learning}
    for row in joined['joins']:
        require(len(row.get('all_pp', [])) == 3
            and {pair.get('pp_rank') for pair in row['all_pp']} == {0, 1, 2}
            and row.get('worker') and row.get('native_terminal'), 'all-PP/native/worker evidence missing')
        links = [row['native_terminal'], *row['worker'],
                 *(pair.get(key) for pair in row['all_pp'] for key in ('before', 'after'))]
        require(all(isinstance(link, dict) and set(link) == {'path', 'sha256'} for link in links),
            'complete all-PP/native/worker source links missing')
    cases = [segment_case(call, by_segment[index], rollout_id=result['rollout_id'], seed=seed,
                         checkpoint=result['model_revision'], task_id='fastapi_14301')
             for index, call in enumerate(calls)]
    native = [row['result']['native_request_id'] for row in joined['joins']]
    external = [row['result']['external_request_id'] for row in joined['joins']]
    require(len(set(native)) == len(native) and len(set(external)) == len(external), 'duplicate request IDs')
    return {'rollout_id': result['rollout_id'], 'run_dir': str(directory), 'attempt_index': index,
        'seed': seed, 'reward': int(receipt['resolved']), 'complete_capture_join_sha256': digest(join_path),
        'result_sha256': digest(directory / 'result.json'), 'segments': cases,
        'all_native_request_ids': native, 'all_external_request_ids': external}


def preflight(path):
    """All file/capture checks happen before CUDA or model construction."""
    path = Path(path).resolve()
    require(LAB / 'experiments' in path.parents and path.name == 'manifest.json', 'fresh lab manifest required')
    manifest = read_json(path)
    require(manifest.get('kind') == 'genuine_episode_world3_replay_parent_manifest_v1'
        and re.fullmatch(r'GENUINEEPISODEWORLD3REPLAY[0-9]+', manifest.get('id', ''))
        and manifest.get('optimizer_steps') == 0 and manifest.get('optimizer_admission') is False
        and manifest.get('thresholds_unchanged') == THRESHOLDS and manifest.get('head_chunk_size') == 8,
        'root diagnostic scope or fixed numerical gate differs')
    require(path.parent.name == manifest['id']
        and manifest.get('unit') == f"grpo-lab-{manifest['id'].lower()}.service", 'exact job identity differs')
    pins = manifest['source_sha256']
    pinned(__file__, pins)
    reference = read_json(pinned(REFERENCE_MANIFEST, pins))
    require(all(pins.get(key) == value for key, value in reference['source_sha256'].items()), 'frozen world3 source scope changed')
    for relative, sha in pins.items():
        require(re.fullmatch('[0-9a-f]{64}', str(sha)), 'invalid source digest')
        pinned(ROOT / relative, pins)
    proof = read_json(pinned(HASH_PROOF, pins))
    stat = (ROOT / proof['model_path']).stat()
    require(proof['actual_full_sha256'] == CHECKPOINT_SHA
        and (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        == tuple(proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns')), 'full checkpoint identity changed')
    parent = read_json(pinned(manifest['capture_parent_manifest'], pins))
    require(parent.get('root_launch_authorized') is True and parent.get('optimizer_admission') is False
        and re.fullmatch(r'real5_K6_capture_parent_manifest_v[3-9]', parent.get('kind', '')),
        'unknown genuine collection source')
    for key, sha in parent['source_sha256'].items():
        require(pins.get(str((LAB / key).relative_to(ROOT))) == sha, 'collector source pin missing')
    for key, sha in parent['repository_source_sha256'].items():
        require(pins.get(key) == sha, 'collector repository source pin missing')
    specs = manifest.get('episodes')
    require(isinstance(specs, list) and 1 <= len(specs) <= 6, 'one to six genuinely complete episodes required')
    episodes = [complete_episode(spec, parent, pins) for spec in specs]
    for key in ('rollout_id', 'run_dir', 'attempt_index'):
        require(len({episode[key] for episode in episodes}) == len(episodes), 'duplicate episode identity')
    for key in ('all_native_request_ids', 'all_external_request_ids'):
        ids = [item for episode in episodes for item in episode[key]]
        require(len(set(ids)) == len(ids), 'request identity reused across episodes')
    return manifest, episodes


def parity_metrics(actual, expected):
    require(len(actual) == len(expected) and actual, 'action score count differs')
    delta = [abs(left - right) for left, right in zip(actual, expected)]
    require(all(math.isfinite(value) for value in delta), 'nonfinite action parity')
    mean, maximum = sum(delta) / len(delta), max(delta)
    return {'mean_abs': mean, 'max_abs': maximum,
        'fixed_gate_passed': mean <= THRESHOLDS['mean_abs'] and maximum <= THRESHOLDS['max_abs'],
        'above_max_threshold': sum(value > THRESHOLDS['max_abs'] for value in delta)}


def run(path):
    manifest, episodes = preflight(path)
    import torch
    import torch.distributed as dist
    import natural17_operation_trace_world3_v1 as controls
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json

    output = Path(path).resolve().parent
    controls.loader.require_loader_scope(controls.previous.prior.controls.BASE)
    admission = read_json(output / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True
        and admission.get('manifest_sha256') == digest(path), 'root admission missing')
    deadline = time.monotonic() + 30
    while not (output / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = read_json(output / 'parent_owned_v1.json')
    original = controls.previous.prior.controls
    FunctionType(original.original_owner_gate.__code__,
        {**original.__dict__, 'UNIT': manifest['unit'], 'RUN_ID': manifest['id']})(manifest, owner)
    require(manifest['resource_request']['physical_gpu_indices'] == [2, 3, 4]
        and manifest['resource_request']['gpu_uuids'] == [row[1] for row in controls.EXPECTED_GPUS]
        and manifest['resource_request']['docker_slots'] == 0,
        'three4090 resource mapping differs')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic()
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'optimizer_admission': False, 'genuine_K6_group_qualified': False,
        'policy_numerical_qualified': False, 'thresholds_unchanged': THRESHOLDS}
    atomic_new_json(output / f'rank_{rank}_started.json', metadata)
    try:
        policy = controls.loader.make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy, original.BASE)
        policy.eval()
        atomic_new_json(output / f'rank_{rank}_model_loaded.json',
            {**metadata, 'elapsed_seconds': time.monotonic() - started})
        episode_results = []
        with torch.no_grad():
            for episode in episodes:
                segments, all_actual, all_expected = [], [], []
                for case in episode['segments']:
                    ids = torch.tensor(case['prompt'] + case['generated'], device='cuda', dtype=torch.long)
                    positions = torch.tensor(case['action_positions'], device='cuda', dtype=torch.long)
                    hidden = policy(ids[None]).squeeze(0)
                    actual = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                        chunk_size=8, softcap=policy.config.final_logit_softcapping).tolist()
                    row = {key: case[key] for key in ('segment_index', 'native_request_id', 'external_request_id',
                        'native_finish_reason', 'http_finish_reason', 'stop_reason')}
                    row.update(prompt_tokens=len(case['prompt']), action_tokens=len(case['generated']),
                        combined_tokens=len(ids), learner_scores=actual, actor_raw_scores=case['server_scores'],
                        parity=parity_metrics(actual, case['server_scores']))
                    segments.append(row)
                    all_actual.extend(actual)
                    all_expected.extend(case['server_scores'])
                    atomic_new_json(output / f"rank_{rank}_episode_{episode['attempt_index']}_segment_{case['segment_index']}.json",
                        {**metadata, **row, 'rollout_id': episode['rollout_id'], 'elapsed_seconds': time.monotonic()-started})
                    del hidden, ids, positions
                episode_results.append({key: value for key, value in episode.items() if key != 'segments'} |
                    {'segments': segments, 'token_weighted_episode_parity': parity_metrics(all_actual, all_expected),
                     'all_segment_gates_passed': all(row['parity']['fixed_gate_passed'] for row in segments)})
        atomic_new_json(output / f'rank_{rank}_result.json', {**metadata,
            'status': 'complete_genuine_episode_diagnostic', 'episodes': episode_results,
            'model_loads': 1, 'elapsed_seconds': time.monotonic()-started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'all_episode_segment_gates_passed': all(row['all_segment_gates_passed'] for row in episode_results)})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.manifest)
