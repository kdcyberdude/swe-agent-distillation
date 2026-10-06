"""GELU-only overlay on frozen world3 loader, genuine segment23/head8+128."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import genuine_episode_segment23_precision_pair_v1 as previous

ROOT, LAB = previous.ROOT, previous.LAB
require, digest, read_json = previous.require, previous.digest, previous.read_json
REVIEW = LAB / 'reports/qat_actor_aligned_gelu_mlp_v1_focused_second_look_v1.json'
REVIEW_SHA = '498fa4e01682583bd86e25f6c1ad06238bcaf799dfbbc71c0cd1c4e167f0c50b'


def preflight(path):
    manifest, episodes = previous.previous.preflight(path)
    pins = manifest['source_sha256']
    previous.previous.pinned(__file__, pins)
    previous.previous.pinned(previous.__file__, pins)
    previous.previous.pinned(REVIEW, pins)
    require(digest(REVIEW) == REVIEW_SHA, 'Reviewed GELU-only source scope changed')
    for relative, sha in read_json(REVIEW)['source_sha256'].items():
        require(pins.get(relative) == sha, 'Reviewed GELU source pin missing or changed')
    require(manifest.get('gelu_only_segment_index') == 23
        and manifest.get('allow_bf16_reduced_precision_reduction') is False
        and manifest.get('audit_head_chunk_sizes') == [8, 128], 'Exact GELU-only/head audit scope required')
    episode, case = previous.selected_episode(episodes)
    return manifest, episode, case


def checked_reference(reference, rank, uuid):
    require(reference.get('status') == 'genuine_segment23_precision_pair_complete'
        and reference.get('rank') == rank and reference.get('uuid') == uuid
        and reference.get('segment_index') == 23 and reference.get('combined_tokens') == 14657
        and reference.get('native_request_id') == 'chatcmpl-873ede6fab7c2841-8f24f0a2'
        and reference.get('original_replay_reference_exact') is True,
        'Completed hardware-bound original/False reference required')
    phases = reference.get('phases', [])
    require(len(phases) == 2 and [p.get('allow_bf16_reduced_precision_reduction') for p in phases]
        == [True, False] and len(phases[1].get('learner_scores', [])) == 935,
        'Exact False935action reference required')
    return phases[1]['learner_scores']


def make_policy(base):
    import natural17_operation_trace_world3_v1 as controls
    from qat_actor_aligned_gelu_mlp_v1 import select_actor_aligned_gelu
    return select_actor_aligned_gelu(controls.loader.make_policy(base))


def run(path):
    manifest, episode, case = preflight(path)  # All capture/source checks before CUDA.
    import torch
    import torch.distributed as dist
    import natural17_operation_trace_world3_v1 as controls
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json

    output = Path(path).resolve().parent
    original = controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission = read_json(output / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True
        and admission.get('manifest_sha256') == digest(path), 'Root admission missing')
    deadline = time.monotonic() + 30
    while not (output / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = read_json(output / 'parent_owned_v1.json')
    FunctionType(original.original_owner_gate.__code__,
        {**original.__dict__, 'UNIT': manifest['unit'], 'RUN_ID': manifest['id']})(manifest, owner)
    require(manifest['resource_request']['physical_gpu_indices'] == [2, 3, 4]
        and manifest['resource_request']['gpu_uuids'] == [row[1] for row in controls.EXPECTED_GPUS]
        and manifest['resource_request']['docker_slots'] == 0, 'Three4090 resource mapping differs')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    reference_path = previous.previous.pinned(
        LAB / f'experiments/GENUINEEPISODEWORLD3REPLAY2/rank_{rank}_result.json', manifest['source_sha256'])
    reference = read_json(reference_path)
    reference_scores = checked_reference(reference, rank, identity['uuid'])
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic()
    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'optimizer_admission': False, 'genuine_K6_group_qualified': False,
        'policy_numerical_qualified': False, 'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1},
        'rollout_id': episode['rollout_id'], 'segment_index': 23,
        'native_request_id': case['native_request_id'], 'complete_capture_join_sha256': episode['complete_capture_join_sha256'],
        'reference_path': str(reference_path), 'reference_sha256': digest(reference_path),
        'review_path': str(REVIEW), 'review_sha256': REVIEW_SHA,
        'allow_bf16_reduced_precision_reduction': False, 'MLP_delta': 'reviewed_actor_FP32_single_round_GELU_only'}
    atomic_new_json(output / f'rank_{rank}_started.json', metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        policy = make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy, original.BASE)  # Frozen loader unchanged.
        policy.eval()
        atomic_new_json(output / f'rank_{rank}_model_loaded.json',
                        {**metadata, 'elapsed_seconds': time.monotonic() - started})
        with torch.no_grad():
            ids = torch.tensor(case['prompt'] + case['generated'], device='cuda', dtype=torch.long)
            positions = torch.tensor(case['action_positions'], device='cuda', dtype=torch.long)
            hidden = policy(ids[None]).squeeze(0)
            audits = []
            for chunk in (8, 128):
                actual = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                    chunk_size=chunk, softcap=policy.config.final_logit_softcapping).tolist()
                audit = {'head_chunk_size': chunk, 'learner_scores': actual,
                    'actor_raw_scores': case['server_scores'],
                    'parity': previous.previous.previous.previous.parity_metrics(actual, case['server_scores']),
                    'outlier201': {'position': 13923, 'token_id': 107,
                        'learner_score': actual[201], 'actor_score': case['server_scores'][201]},
                    'elapsed_seconds': time.monotonic() - started}
                audits.append(audit)
                atomic_new_json(output / f'rank_{rank}_head_{chunk}.json', {**metadata, **audit})
            delta = [abs(a - b) for a, b in zip(audits[0]['learner_scores'], audits[1]['learner_scores'])]
            reference_delta = [abs(a - b) for a, b in zip(audits[0]['learner_scores'], reference_scores)]
            tensor_path = output / f'rank_{rank}_outlier_head_rows.pt'
            with tensor_path.open('xb') as stream:
                torch.save({'head_rows': hidden.index_select(0, positions[200:208] - 1).cpu(),
                            'action_indices': list(range(200, 208))}, stream)
        atomic_new_json(output / f'rank_{rank}_result.json', {**metadata,
            'status': 'genuine_segment23_actor_GELU_head_audit_complete', 'head_audits': audits,
            'head8_vs_head128': {'exact_equal': delta == [0.] * len(delta),
                'mean_abs': sum(delta) / len(delta), 'max_abs': max(delta)},
            'GELU_only_vs_original_False': {'mean_abs': sum(reference_delta) / len(reference_delta),
                'max_abs': max(reference_delta)}, 'model_loads': 1, 'backbone_forwards': 1,
            'prompt_tokens': 13722, 'action_tokens': 935, 'combined_tokens': 14657,
            'outlier_head_rows_path': str(tensor_path), 'outlier_head_rows_sha256': digest(tensor_path),
            'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'scope': 'Only actual recovered segment23/head8+128. Frozen world3 factory8/loader with reviewed '
                     'GELU selector only; factory10 has identical forward overlay and separate attention8 backward. '
                     'No whole-policy, all-six episode numerical or optimizer admission.'})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json',
                        {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
