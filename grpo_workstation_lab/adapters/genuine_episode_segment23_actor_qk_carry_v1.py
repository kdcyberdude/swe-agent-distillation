"""One load: explicit actor norm-stat carry, two GELU arms and real attention capture."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import genuine_episode_segment23_actor_gelu_v1 as previous

ROOT, LAB = previous.ROOT, previous.LAB
require, digest, read_json = previous.require, previous.digest, previous.read_json
GLOBAL_PROOF = LAB / 'reports/actor_compiled_global512_QKnorm_RoPE_CPU_source_readout_v1.json'
GLOBAL_PROOF_SHA = 'f7790d57755b9b9a5cae4fc575340c7ae74b17ed0a5640ded98d2e7cbcaf1534'
DECODER_PROOF = LAB / 'reports/qat_actor_fused_norm_carry_v1_CPU_candidate.json'
DECODER_PROOF_SHA = '14619ecb7046deefc2ce045d30cc103b8a0ecfa83cc56a87ffa864f5987bd1e9'


def preflight(path):
    manifest, episodes = previous.previous.previous.preflight(path)
    pins = manifest['source_sha256']
    for relative in ('adapters/genuine_episode_segment23_actor_qk_carry_v1.py',
                     'adapters/genuine_episode_segment23_actor_qk_decoder_v1.py',
                     'adapters/genuine_attention_tile_capture_v1.py',
                     'adapters/genuine_episode_segment23_actor_qk_rope_v1.py',
                     'adapters/qat_actor_fused_norm_carry_v1.py',
                     'adapters/genuine_episode_segment23_actor_gelu_v1.py',
                     'adapters/genuine_episode_segment23_precision_pair_v1.py',
                     'adapters/qat_actor_aligned_qk_rope_v1.py',
                     'adapters/qat_bf16_recomputed_policy_v11.py'):
        previous.previous.previous.pinned(LAB / relative, pins)
    for proof in (previous.REVIEW, GLOBAL_PROOF, DECODER_PROOF):
        previous.previous.previous.pinned(proof, pins)
        for relative, sha in read_json(proof)['source_sha256'].items():
            require(pins.get(relative) == sha, 'Arithmetic source evidence pin differs')
    require(digest(previous.REVIEW) == previous.REVIEW_SHA
        and digest(GLOBAL_PROOF) == GLOBAL_PROOF_SHA
        and digest(DECODER_PROOF) == DECODER_PROOF_SHA, 'Pinned arithmetic evidence changed')
    require(manifest.get('qk_carry_segment_index') == 23
        and manifest.get('diagnostic_arms') == ['QK_plus_carry', 'GELU_plus_QK_plus_carry']
        and manifest.get('allow_bf16_reduced_precision_reduction') is False
        and manifest.get('audit_head_chunk_sizes') == [8, 128], 'Exact two-arm diagnostic scope required')
    return (manifest, *previous.previous.selected_episode(episodes))


def checked_qk_reference(reference, rank, uuid):
    require(reference.get('status') == 'genuine_segment23_actor_QK_decoder_two_arm_complete'
        and reference.get('rank') == rank and reference.get('uuid') == uuid
        and reference.get('segment_index') == 23 and reference.get('combined_tokens') == 14657
        and reference.get('native_request_id') == 'chatcmpl-873ede6fab7c2841-8f24f0a2'
        and reference.get('allow_bf16_reduced_precision_reduction') is False
        and reference.get('model_loads') == 1 and reference.get('backbone_forwards') == 2,
        'Completed same-hardware QK two-arm reference required')
    phases = reference.get('phases', [])
    require([p.get('arm') for p in phases] == ['QK_plus_decoder', 'GELU_plus_QK_plus_decoder'], 'Exact baseline arms required')
    scores = {}
    for phase in phases:
        audits = phase.get('head_audits', [])
        require(phase.get('head8_vs_head128', {}).get('exact_equal') is True
            and [a.get('head_chunk_size') for a in audits] == [8, 128]
            and len(audits[0].get('learner_scores', [])) == 935
            and audits[0]['learner_scores'] == audits[1].get('learner_scores'), 'Exact935action head audit required')
        scores[phase['arm']] = audits[0]['learner_scores']
    return scores


def make_policy(base):
    import genuine_episode_segment23_actor_qk_rope_v1 as qk
    from qat_actor_fused_norm_carry_v1 import select_actor_fused_norm_carry
    return select_actor_fused_norm_carry(qk.make_policy(base))


def run(path):
    manifest, episode, case = preflight(path)
    import torch
    import torch.distributed as dist
    import natural17_operation_trace_world3_v1 as controls
    import qat_bf16_softcap_logprobs_v1 as scoring
    from qat_actor_aligned_gelu_mlp_v1 import select_actor_aligned_gelu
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
    reference_path = previous.previous.previous.pinned(
        LAB / f'experiments/GENUINEEPISODEWORLD3REPLAY5/rank_{rank}_result.json', manifest['source_sha256'])
    references = checked_qk_reference(read_json(reference_path), rank, identity['uuid'])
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
        'allow_bf16_reduced_precision_reduction': False, 'decoder_delta': 'bounded1024_actor_57_variance_carries_2_PP_resets_FP32_terminal_norm',
        'QK_delta': 'bounded1024_FP32_norm_plus_RoPE_final_BF16_round', 'global_source_proof_sha256': GLOBAL_PROOF_SHA,
        'decoder_source_proof_sha256': DECODER_PROOF_SHA}
    atomic_new_json(output / f'rank_{rank}_started.json', metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        policy = make_policy(original.BASE)
        from genuine_attention_tile_capture_v1 import ActualAttentionTileCapture
        recorder = ActualAttentionTileCapture() if rank == 0 else None
        if recorder is not None:
            recorder.install(policy)
        policy, _ = controls.loader.init_policy(policy, original.BASE)
        policy.eval()
        atomic_new_json(output / f'rank_{rank}_model_loaded.json',
                        {**metadata, 'elapsed_seconds': time.monotonic() - started})
        phases, outlier_rows, captures = [], {}, []
        with torch.no_grad():
            ids = torch.tensor(case['prompt'] + case['generated'], device='cuda', dtype=torch.long)
            positions = torch.tensor(case['action_positions'], device='cuda', dtype=torch.long)
            for arm in ('QK_plus_carry', 'GELU_plus_QK_plus_carry'):
                if arm == 'GELU_plus_QK_plus_carry':
                    select_actor_aligned_gelu(policy)
                if recorder is not None:
                    recorder.begin(arm, full_tile=arm == 'QK_plus_carry')
                hidden = policy(ids[None]).squeeze(0)
                audits = []
                for chunk in (8, 128):
                    scores = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                        chunk_size=chunk, softcap=policy.config.final_logit_softcapping).tolist()
                    audit = {'head_chunk_size': chunk, 'learner_scores': scores,
                        'actor_raw_scores': case['server_scores'],
                        'parity': previous.previous.previous.previous.previous.parity_metrics(scores, case['server_scores']),
                        'outlier201': {'position': 13923, 'token_id': 107,
                            'learner_score': scores[201], 'actor_score': case['server_scores'][201]}}
                    audits.append(audit)
                    atomic_new_json(output / f'rank_{rank}_{arm}_head_{chunk}.json', {**metadata, **audit, 'arm': arm})
                head_delta = [abs(a-b) for a,b in zip(audits[0]['learner_scores'], audits[1]['learner_scores'])]
                reference_id = 'QK_plus_decoder' if arm == 'QK_plus_carry' else 'GELU_plus_QK_plus_decoder'
                ref_delta = [abs(a-b) for a,b in zip(audits[0]['learner_scores'], references[reference_id])]
                phases.append({'arm': arm, 'head_audits': audits,
                    'head8_vs_head128': {'exact_equal': head_delta == [0.] * 935,
                        'mean_abs': sum(head_delta)/935, 'max_abs': max(head_delta)},
                    'versus_same_GELU_QK_decoder_state_without_stat_carry': {'reference_id': reference_id,
                        'mean_abs': sum(ref_delta)/935, 'max_abs': max(ref_delta)},
                    'elapsed_seconds': time.monotonic()-started})
                outlier_rows[arm] = hidden.index_select(0, positions[200:208]-1).cpu().clone()
                del hidden
                if recorder is not None:
                    captures.append(recorder.write_phase(output / f'rank_0_attention_inputs_{arm}.pt',
                        {'manifest_path':str(Path(path).resolve()),'manifest_sha256':digest(path),
                         'rollout_id':episode['rollout_id'],'native_request_id':case['native_request_id'],
                         'external_request_id':case['external_request_id'],
                         'complete_capture_join_sha256':episode['complete_capture_join_sha256'],
                         'rank':rank,'uuid':identity['uuid'],'invocation_id':os.environ['INVOCATION_ID']}))
                    atomic_new_json(output / f'rank_0_attention_capture_{arm}.json',captures[-1])
        tensor_path = output / f'rank_{rank}_outlier_head_rows.pt'
        with tensor_path.open('xb') as stream:
            torch.save({'outlier_head_rows': outlier_rows, 'action_indices': list(range(200, 208)),
                        'target_ids': ids.index_select(0, positions[200:208]).cpu()}, stream)
        atomic_new_json(output / f'rank_{rank}_result.json', {**metadata,
            'status': 'genuine_segment23_actor_QK_carry_two_arm_complete', 'phases': phases,
            'attention_captures':captures,
            'model_loads': 1, 'backbone_forwards': 2, 'prompt_tokens': 13722,
            'action_tokens': 935, 'combined_tokens': 14657,
            'outlier_head_rows_path': str(tensor_path), 'outlier_head_rows_sha256': digest(tensor_path),
            'elapsed_seconds': time.monotonic()-started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'scope': 'Only actual segment23; frozen world3 loader with bounded QK/RoPE plus57 within-PP variance carries/2resets/fusedterminalnorm, then GELU overlay. '
                     'Initialembedding norm and attention backend unchanged; captures are read-only; no optimizer or whole-policy admission.'})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
