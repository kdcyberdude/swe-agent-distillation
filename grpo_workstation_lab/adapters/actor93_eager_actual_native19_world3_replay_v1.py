"""One native19 load replays the two actually sampled eager diagnostic requests."""
import argparse
from datetime import timedelta
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import actor93_eager_actual_replay_binding_v1 as binding
import genuine_episode_world3_replay_v1 as cases
import natural17_operation_trace_world3_v1 as controls
import qat_actor_native_marlin_linear_v1 as native
import qat_bf16_recomputed_policy_v19 as factory

ROOT, LAB = cases.ROOT, cases.LAB
IDENT = 'ACTOR93EAGERACTUALNATIVE19WORLD3V1'
UNIT = 'grpo-lab-actor93eageractualnative19world3v1.service'
require, digest, read_json = cases.require, cases.digest, cases.read_json


def preflight(path):
    path = Path(path).resolve(); manifest = read_json(path)
    require(path == LAB/'experiments'/IDENT/'manifest.json'
        and manifest.get('kind') == 'actor93_eager_actual_native19_world3_parent_manifest_v1'
        and manifest.get('id') == IDENT and manifest.get('unit') == UNIT
        and manifest.get('optimizer_steps') == 0 and manifest.get('optimizer_admission') is False
        and manifest.get('thresholds_unchanged') == cases.THRESHOLDS
        and manifest.get('head_chunk_size') == 128 and manifest.get('allow_bf16_reduced_precision_reduction') is False
        and manifest.get('policy_factory') == 'qat_bf16_recomputed_policy_v19', 'Exact fresh native19 diagnostic scope required')
    pins = manifest['source_sha256']
    for relative in pins: cases.pinned(ROOT/relative, pins)
    for source in (__file__, binding.__file__, factory.__file__, native.__file__, controls.__file__):
        cases.pinned(source, pins)
    reference = read_json(cases.pinned(cases.REFERENCE_MANIFEST, pins))
    require(all(pins.get(k) == v for k, v in reference['source_sha256'].items()), 'Frozen world3 closure differs')
    proof = read_json(cases.pinned(cases.HASH_PROOF, pins)); stat = (ROOT/proof['model_path']).stat()
    require(proof['actual_full_sha256'] == cases.CHECKPOINT_SHA and
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) ==
        tuple(proof[k] for k in ('device', 'inode', 'size_bytes', 'mtime_ns')), 'Canonical checkpoint identity changed')
    evidence, segments = binding.validate(manifest['actual_eager_evidence'], pins)
    require([len(row['generated']) for row in segments] == [183, 8]
        and [len(row['prompt']) for row in segments] == [1302, 12109], 'Two actual eager requests differ')
    request = manifest['resource_request']
    require(request['physical_gpu_indices'] == [2, 3, 4]
        and request['gpu_uuids'] == [row[1] for row in controls.EXPECTED_GPUS]
        and request['host_ram_peak_gib_estimate'] == 112 and request['host_ram_reserve_gib'] == 16
        and request['docker_slots'] == 0, 'Native world3 resource/UUID bounds differ')
    return manifest, evidence, segments


def run(path):
    manifest, evidence, segments = preflight(path)
    import torch
    import torch.distributed as dist
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json
    output = Path(path).resolve().parent
    original = controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission = read_json(output/'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True and admission.get('manifest_sha256') == digest(path), 'Root admission missing')
    deadline = time.monotonic()+30
    while not (output/'parent_owned_v1.json').exists() and time.monotonic() < deadline: time.sleep(.1)
    FunctionType(original.original_owner_gate.__code__,
        {**original.__dict__, 'UNIT': UNIT, 'RUN_ID': IDENT})(manifest, read_json(output/'parent_owned_v1.json'))
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic(); prior = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'optimizer_admission': False, 'policy_numerical_qualified': False,
        'historical_scores_used': False, 'actual_eager_evidence': manifest['actual_eager_evidence'],
        'thresholds_unchanged': cases.THRESHOLDS, 'head_chunk_size': 128,
        'allow_bf16_reduced_precision_reduction': False}
    atomic_new_json(output/f'rank_{rank}_started.json', metadata)
    try:
        policy = factory.make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy, original.BASE); policy.eval()
        atomic_new_json(output/f'rank_{rank}_model_loaded.json', {**metadata, 'elapsed_seconds': time.monotonic()-started})
        results, saved, all_actual, all_expected = [], [], [], []
        with torch.no_grad():
            for case, joined in zip(segments, evidence['requests']):
                ids = torch.tensor(case['prompt']+case['generated'], device='cuda', dtype=torch.long)
                positions = torch.tensor(case['action_positions'], device='cuda', dtype=torch.long)
                hidden = policy(ids[None]).squeeze(0)
                actual = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                    chunk_size=128, softcap=policy.config.final_logit_softcapping).tolist()
                heads = []
                for capture in joined['captures']:
                    index = capture['action_index']; actor = read_json(capture['record']['path'])
                    row = hidden[len(case['prompt'])+index-1:len(case['prompt'])+index]
                    logits = policy.lm_head(row)[0]
                    cap = policy.config.final_logit_softcapping
                    capped = logits if cap is None else torch.tanh(logits/cap)*cap
                    log_probs = torch.log_softmax(capped.float(), dim=-1)
                    actual_token, watched_token = case['generated'][index], actor['target_token_id']
                    require(abs(float(log_probs[actual_token])-actual[index]) <= 2e-5, 'Selected actual token head audit differs')
                    actor_hidden = torch.load(capture['hidden']['path'], map_location='cpu', weights_only=True)['hidden_row']
                    own_hidden = row.detach().to('cpu', copy=True)
                    delta = (own_hidden.float()-actor_hidden.float()).abs()
                    saved.append({'segment_index': case['segment_index'], 'action_index': index,
                        'actual_sampled_token': actual_token, 'watched_historical_token': watched_token,
                        'query_position': len(case['prompt'])+index-1, 'native_request_id': case['native_request_id'],
                        'hidden_row': own_hidden, 'actor_hidden': capture['hidden']})
                    heads.append({'action_index': index, 'actual_sampled_token': actual_token,
                        'actor_sampled_raw_score': case['server_scores'][index], 'learner_sampled_raw_score': actual[index],
                        'watched_historical_token': watched_token, 'historical_prefix_equal': actor['historical_prefix_equal'],
                        'learner_watched_pre_softcap': float(logits[watched_token].float()),
                        'learner_watched_post_softcap': float(capped[watched_token].float()),
                        'learner_FP32_logsumexp': float(torch.logsumexp(capped.float(), dim=-1)),
                        'learner_watched_raw_logprob': float(log_probs[watched_token]),
                        'actual_actor_capture': capture, 'hidden_changed_values': int((delta != 0).sum()),
                        'hidden_mean_abs': float(delta.mean()), 'hidden_max_abs': float(delta.max())})
                    del logits, capped, log_probs, actor_hidden, own_hidden, delta, row
                result = {key: case[key] for key in ('segment_index', 'native_request_id', 'external_request_id',
                    'native_finish_reason', 'http_finish_reason', 'stop_reason')}
                result.update(prompt_tokens=len(case['prompt']), action_tokens=len(case['generated']), combined_tokens=len(ids),
                    learner_scores=actual, actor_raw_scores=case['server_scores'], parity=cases.parity_metrics(actual, case['server_scores']), heads=heads)
                results.append(result); all_actual.extend(actual); all_expected.extend(case['server_scores'])
                atomic_new_json(output/f"rank_{rank}_request_{case['segment_index']}.json", {**metadata, **result})
                del hidden, ids, positions
        hidden_path = output/f'rank_{rank}_selected_hidden_rows.pt'
        with hidden_path.open('xb') as stream: torch.save({'kind': 'fresh_eager_native19_learner_rows_v1', 'rows': saved}, stream)
        atomic_new_json(output/f'rank_{rank}_result.json', {**metadata,
            'status': 'actor93_eager_actual_native19_world3_replay_v1_complete', 'requests': results,
            'all_action_parity': cases.parity_metrics(all_actual, all_expected),
            'all_request_gates_passed': all(row['parity']['fixed_gate_passed'] for row in results),
            'selected_hidden_rows': binding.linked(hidden_path), 'native_backend': native.cache_readout(),
            'model_loads': 1, 'elapsed_seconds': time.monotonic()-started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'scope': 'Actual fresh eager actor tokens and scores only; one native19 world3 load. Full191actions, three observed actual head rows. No historical score replacement, optimizer, reward or K6 admission.'})
    except Exception:
        atomic_new_json(output/f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--manifest', required=True)
    parser.add_argument('--preflight-only', action='store_true'); args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
