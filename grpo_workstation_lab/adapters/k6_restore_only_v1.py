"""Verify one published K6 checkpoint operationally, with zero optimizer steps."""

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

import genuine_episode_world3_replay_v1 as controls

ROOT, LAB = controls.ROOT, controls.LAB
SOURCE_RECORD = LAB / 'reports/qat_recomputed_serial_update_v9_cpu_candidate.json'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checkpoint_identity(metadata, source, contract, prepared_sha):
    require(metadata.get('contract') == contract and metadata.get('source_sha256') == source
        and metadata.get('base_sha256') == controls.CHECKPOINT_SHA
        and metadata.get('updates_completed') == 1
        and metadata.get('applied_prepared_sha256') == [prepared_sha]
        and metadata.get('source_policy_version') == 'base'
        and isinstance(metadata.get('policy_version'), str) and metadata['policy_version']
        and metadata['policy_version'] != 'base'
        and re.fullmatch('[0-9a-f]{64}', metadata.get('adapter_sha256', ''))
        and metadata.get('status') == 'update_export_reload_complete_gpu_resume_evaluation_still_required',
        'one actual published update with exact consumed-group/source identity required')
    ranks = metadata.get('rank_state_sha256')
    require(isinstance(ranks, dict) and set(ranks) == {str(rank) for rank in range(6)}
        and all(set(row) == {'optimizer', 'rng'} and all(re.fullmatch('[0-9a-f]{64}', sha) for sha in row.values())
                for row in ranks.values()), 'all six optimizer/RNG checkpoint hashes required')


def preflight(path):
    path = Path(path).resolve()
    manifest = controls.read_json(path)
    require(LAB / 'experiments' in path.parents
        and manifest.get('kind') == 'k6_restore_only_parent_manifest_v1'
        and re.fullmatch(r'K6RESTOREONLY[0-9]+', manifest.get('id', ''))
        and path.parent.name == manifest['id']
        and manifest.get('unit') == f"grpo-lab-{manifest['id'].lower()}.service"
        and manifest.get('root_restore_evaluation_authorized') is True
        and manifest.get('optimizer_steps') == 0 and manifest.get('optimizer_admission') is False,
        'explicit root zero-step restore-only admission required')
    pins = manifest['source_sha256']
    for relative in pins:
        controls.pinned(ROOT / relative, pins)
    controls.pinned(__file__, pins)
    source = controls.read_json(controls.pinned(SOURCE_RECORD, pins))['source_sha256']
    require(all(pins.get(relative) == sha for relative, sha in source.items()), 'unchanged serial9 source scope required')
    proof = controls.read_json(controls.pinned(manifest['checkpoint_full_hash_proof'], pins))
    stat = (ROOT / proof['model_path']).stat()
    require(proof.get('actual_full_sha256') == controls.CHECKPOINT_SHA
        and (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        == tuple(proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns')), 'full QAT checkpoint identity differs')
    import qat_recomputed_serial_update_v9 as learner
    update = Path(manifest['update_dir']).resolve()
    require(LAB / 'experiments' in update.parents and update.is_dir() and not update.name.endswith('.partial'),
        'published immutable update directory required')
    metadata = controls.read_json(controls.pinned(update / 'training_state.json', pins))
    prepared = controls.pinned(manifest['prepared_rollouts'], pins)
    provenance = controls.pinned(manifest['prepared_provenance'], pins)
    prepared_sha = controls.digest(prepared)
    checkpoint_identity(metadata, source, learner.CONTRACT, prepared_sha)
    require(metadata['runtime_contract']['prepared_sha256'] == prepared_sha
        and metadata['runtime_contract']['provenance_sha256'] == controls.digest(provenance)
        and metadata['runtime_contract']['next_policy_version'] == metadata['policy_version']
        and metadata['runtime_contract']['maximum_segment_tokens'] == 32768,
        'consumed genuine preparation differs from published update')
    learner.verify_preparation(prepared, provenance, controls.CHECKPOINT_SHA)
    rollouts = learner.validate_rollouts(prepared, 'base', controls.CHECKPOINT_SHA, 32768)
    require(any(learner.old.resum.rollout_advantages(rollouts).values()), 'zero-variance group cannot produce an update')
    learner.old.resum.verify_adapter_manifest(update, metadata['adapter_sha256'])
    for name in ('adapter_model.safetensors', 'adapter_manifest.json', 'adapter_config.json'):
        controls.pinned(update / name, pins)
    adapter_config = controls.read_json(update / 'adapter_config.json')
    require(adapter_config.get('r') == 32 and adapter_config.get('lora_alpha') == 64
        and adapter_config.get('lora_dropout') == 0 and adapter_config.get('target_modules') == ['q_proj', 'v_proj']
        and Path(adapter_config.get('base_model_name_or_path', '')).resolve() == learner.BASE.resolve()
        and controls.read_json(update / 'adapter_manifest.json').get('adapter_dtype') == 'bfloat16',
        'exported BF16 rank32 adapter configuration differs')
    for rank in range(6):
        report = controls.read_json(controls.pinned(update / f'update-rank{rank}.json', pins))
        parity = report.get('parity', {})
        require(report.get('rank') == rank and report.get('optimizer_steps') == 1
            and report.get('adapter_sha256') == metadata['adapter_sha256']
            and report.get('source_sha256') == source
            and parity.get('actions', 0) > 0 and parity.get('mean_limit') == .02 and parity.get('max_limit') == .10
            and math.isfinite(parity.get('mean_abs_error', math.inf))
            and parity['mean_abs_error'] <= .02 and parity.get('max_abs_error', math.inf) <= .10,
            'actual all-rank update and unchanged actor parity proof required')
        for name, sha in metadata['rank_state_sha256'][str(rank)].items():
            require(controls.digest(controls.pinned(update / f'{name}-rank{rank}.pt', pins)) == sha,
                'saved optimizer/RNG state changed')
    return manifest, metadata, rollouts[0].segments[0]


def state_summary(value):
    """Canonical small optimizer state/tensor digest; no model tensors included."""
    import torch
    digest = hashlib.sha256()
    tensor_count, step_values = 0, []

    def visit(item, name):
        nonlocal tensor_count
        if isinstance(item, torch.Tensor):
            tensor = item.to_local() if hasattr(item, 'to_local') else item
            tensor = tensor.detach().cpu().contiguous()
            digest.update((name+str(tensor.dtype)+str(tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
            tensor_count += 1
            if name.endswith('/step'):
                require(tensor.numel() == 1, 'scalar optimizer step required')
                step_values.append(float(tensor.item()))
        elif isinstance(item, dict):
            for key in sorted(item, key=lambda key: str(key)):
                visit(item[key], name+'/'+str(key))
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(child, name+'/'+str(index))
        else:
            digest.update((name+repr(item)).encode())

    visit(value, '')
    return {'sha256': digest.hexdigest(), 'tensor_count': tensor_count,
        'optimizer_step_values': step_values}


def run(path):
    manifest, metadata, segment = preflight(path)
    import torch
    import torch.distributed as dist
    import qat_recomputed_serial_update_v9 as learner
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json
    from qat_load_probe import EXPECTED_GPUS, require_lease, verify_rank_gpu

    require_lease(learner.BASE)
    output = Path(path).resolve().parent
    admission = controls.read_json(output / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True
        and admission.get('manifest_sha256') == controls.digest(path), 'root restore admission changed')
    deadline = time.monotonic()+30
    while not (output / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = controls.read_json(output / 'parent_owned_v1.json')
    import qat_bf16_context32k_backward_v5 as ownership
    FunctionType(ownership.original_owner_gate.__code__,
        {**ownership.__dict__, 'UNIT': manifest['unit'], 'RUN_ID': manifest['id']})(manifest, owner)
    require(manifest['resource_request']['physical_gpu_indices'] == list(range(6))
        and manifest['resource_request']['gpu_uuids'] == [gpu[1] for gpu in EXPECTED_GPUS]
        and manifest['resource_request']['docker_slots'] == 0, 'exact six-GPU restore resource lease required')
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = verify_rank_gpu(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic()
    evidence = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'manifest_sha256': controls.digest(path),
        'optimizer_steps': 0, 'optimizer_admission': False, 'updates_completed_unchanged': 1,
        'consumed_prepared_sha256': metadata['applied_prepared_sha256'][0],
        'evaluation_source': {'prepared_rollout_index': 0, 'segment_index': 0, 'full_segment': True,
            'input_ids_sha256': hashlib.sha256(json.dumps(segment.input_ids).encode()).hexdigest(),
            'action_mask_sha256': hashlib.sha256(json.dumps(segment.action_mask).encode()).hexdigest()}}
    atomic_new_json(output / f'rank_{rank}_started.json', evidence)
    try:
        policy = learner.factory.make_policy(learner.BASE)
        policy, _ = learner.factory.init_policy(policy, learner.BASE)
        policy.eval()
        device = torch.device('cuda', rank)
        optimizer = torch.optim.AdamW((parameter for parameter in policy.parameters() if parameter.requires_grad),
            lr=metadata['runtime_contract']['learning_rate'])
        update = Path(manifest['update_dir'])
        learner.old.resum.load_adapter(policy, update)
        expected_adapter = learner.adapter_checksum(learner.old.resum.adapter_state(policy))
        require(expected_adapter == metadata['adapter_sha256'], 'exported BF16 adapter bytes differ')
        ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
        positions = torch.tensor([index for index, active in enumerate(segment.action_mask) if active],
            dtype=torch.long, device=device)

        def evaluate():
            with torch.no_grad():
                hidden = policy(ids[None]).squeeze(0)
                scores = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                    chunk_size=128, softcap=policy.config.final_logit_softcapping).detach().cpu()
            require(torch.isfinite(scores).all() and scores.numel() == positions.numel(), 'full genuine segment scores nonfinite')
            return scores

        before = evaluate()
        target = next(parameter for name, parameter in policy.named_parameters() if name.endswith('lora_B.weight'))
        with torch.no_grad():
            (target.to_local() if hasattr(target, 'to_local') else target).add_(.125)
        require(learner.adapter_checksum(learner.old.resum.adapter_state(policy)) != expected_adapter,
            'adapter perturbation was ineffective')
        learner.restore_resume(policy, optimizer, update, rank, device)
        saved_rng = torch.load(update / f'rng-rank{rank}.pt', map_location='cpu', weights_only=True)
        require(torch.equal(torch.get_rng_state(), saved_rng['cpu'])
            and torch.equal(torch.cuda.get_rng_state(device), saved_rng['cuda']), 'CPU/CUDA RNG restore differs')
        actual_state = state_summary(optimizer.state_dict())
        expected_state = state_summary(torch.load(update / f'optimizer-rank{rank}.pt', map_location=device, weights_only=True))
        require(actual_state == expected_state and actual_state['tensor_count'] > 0
            and actual_state['optimizer_step_values'] and set(actual_state['optimizer_step_values']) == {1.},
            'optimizer tensor/step state did not restore exactly')
        restored_adapter = learner.adapter_checksum(learner.old.resum.adapter_state(policy))
        require(restored_adapter == expected_adapter, 'restored BF16 adapter differs from exported checkpoint')
        after = evaluate()
        require(torch.equal(before, after), 'exported and fully resumed genuine segment scores differ')
        atomic_new_json(output / f'rank_{rank}_result.json', {**evidence,
            'status': 'restore_only_full_genuine_segment_complete', 'adapter_sha256': restored_adapter,
            'optimizer_state': actual_state, 'CPU_CUDA_RNG_exact': True,
            'exported_vs_restored_scores_exact': True, 'sampled_action_scores': after.tolist(),
            'input_tokens': len(segment.input_ids), 'sampled_actions': len(after),
            'selected_negative_log_likelihood': float(-after.float().mean()),
            'elapsed_seconds': time.monotonic()-started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device)})
    except Exception:
        atomic_new_json(output / f'rank_{rank}_failure.json', {**evidence, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    run(args.manifest)
