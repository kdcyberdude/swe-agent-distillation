"""One genuine segment, paired dense reduction settings under one model load."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import genuine_episode_world3_replay_v3 as previous

ROOT, LAB = previous.ROOT, previous.LAB
require, digest, read_json = previous.require, previous.digest, previous.read_json


def selected_episode(episodes):
    require(len(episodes) == 1 and episodes[0]['attempt_index'] == 0
        and episodes[0]['seed'] == 2026092900, 'Exact recovered episode00 required')
    episode = episodes[0]
    require(len(episode['segments']) == 24, 'Original completed24call episode required')
    case = episode['segments'][23]
    require(case['segment_index'] == 23 and len(case['prompt']) == 13722
        and len(case['generated']) == 935 and len(case['action_positions']) == 935
        and case['action_positions'] == list(range(13722, 14657))
        and case['generated'][201] == 107
        and case['server_scores'][201] == -2.695117950439453,
        'Actual segment23/outlier/token provenance differs')
    return episode, case


def preflight(path):
    manifest, episodes = previous.preflight(path)  # Frozen complete24call/source/root recovery checks.
    previous.pinned(__file__, manifest['source_sha256'])
    require(manifest.get('paired_segment_index') == 23
        and manifest.get('paired_allow_bf16_reduced_precision_reduction') == [True, False],
        'Only the authorized original/False segment23 pair is admitted')
    episode, case = selected_episode(episodes)
    return manifest, episode, case


def run(path):
    manifest, episode, case = preflight(path)  # All token/provenance checks precede CUDA.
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
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic()
    flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'optimizer_admission': False, 'genuine_K6_group_qualified': False,
        'policy_numerical_qualified': False, 'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1},
        'rollout_id': episode['rollout_id'], 'segment_index': 23,
        'native_request_id': case['native_request_id'], 'external_request_id': case['external_request_id'],
        'complete_capture_join_sha256': episode['complete_capture_join_sha256'],
        'original_allow_bf16_reduced_precision_reduction': flag}
    atomic_new_json(output / f'rank_{rank}_started.json', metadata)
    try:
        reference_path = previous.pinned(
            LAB / f'experiments/GENUINEEPISODEWORLD3REPLAY1/rank_{rank}_result.json', manifest['source_sha256'])
        reference = read_json(reference_path)
        require(reference['uuid'] == identity['uuid'], 'Original replay hardware reference differs')
        old_scores = reference['episodes'][0]['segments'][23]['learner_scores']
        policy = controls.loader.make_policy(original.BASE)
        policy, _ = controls.loader.init_policy(policy, original.BASE)
        policy.eval()
        atomic_new_json(output / f'rank_{rank}_model_loaded.json',
                        {**metadata, 'elapsed_seconds': time.monotonic() - started})
        ids = torch.tensor(case['prompt'] + case['generated'], device='cuda', dtype=torch.long)
        positions = torch.tensor(case['action_positions'], device='cuda', dtype=torch.long)
        phases = []
        outlier_head_rows = {}
        with torch.no_grad():
            for setting in (True, False):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = setting
                hidden = policy(ids[None]).squeeze(0)
                actual = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                    chunk_size=8, softcap=policy.config.final_logit_softcapping).tolist()
                phase = {'allow_bf16_reduced_precision_reduction': setting,
                    'learner_scores': actual, 'actor_raw_scores': case['server_scores'],
                    'parity': previous.previous.previous.parity_metrics(actual, case['server_scores']),
                    'outlier201': {'position': 13923, 'token_id': 107,
                        'learner_score': actual[201], 'actor_score': case['server_scores'][201],
                        'hidden_preceding_first16': hidden[13922, :16].float().tolist()},
                    'elapsed_seconds': time.monotonic() - started}
                phases.append(phase)
                outlier_head_rows[str(setting)] = hidden.index_select(0, positions[200:208] - 1).cpu().clone()
                atomic_new_json(output / f'rank_{rank}_phase_{int(setting)}.json', {**metadata, **phase})
                del hidden
        tensor_path = output / f'rank_{rank}_outlier_head_rows.pt'
        with tensor_path.open('xb') as stream:
            torch.save({'outlier_head_rows': outlier_head_rows, 'action_indices': list(range(200, 208)),
                'target_ids': ids.index_select(0, positions[200:208]).cpu()}, stream)
        delta = [abs(left - right) for left, right in zip(phases[0]['learner_scores'], phases[1]['learner_scores'])]
        atomic_new_json(output / f'rank_{rank}_result.json', {**metadata,
            'status': 'genuine_segment23_precision_pair_complete', 'phases': phases,
            'phase_score_difference': {'mean_abs': sum(delta) / len(delta), 'max_abs': max(delta)},
            'original_replay_reference_path': str(reference_path),
            'original_replay_reference_exact': phases[0]['learner_scores'] == old_scores,
            'outlier_head_rows_path': str(tensor_path), 'outlier_head_rows_sha256': digest(tensor_path),
            'model_loads': 1, 'backbone_forwards': 2, 'prompt_tokens': 13722,
            'action_tokens': 935, 'combined_tokens': 14657, 'head_chunk_size': 8,
            'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'scope': 'One exact genuine segment paired setting only; no compiled rounding change, '
                     'no other23segment repeat, no optimizer or whole-policy admission.'})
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
