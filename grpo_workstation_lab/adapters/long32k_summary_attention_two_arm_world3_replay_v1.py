"""One base-only load; every genuine validation postcompaction action, two arms."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import long32k_summary_replay_binding_v1 as binding
import genuine_episode_world3_replay_v1 as cases
import natural17_operation_trace_world3_v1 as controls
import qat_bf16_recomputed_policy_v26 as factory
import gemma_tiled_efficient_training_v9 as candidate_attention
import gemma_tiled_efficient_training_v8 as original_attention

ROOT, LAB = cases.ROOT, cases.LAB
IDENT = 'LONG32KSUMMARYATTENTIONPAIRWORLD3V1'
UNIT = 'grpo-lab-long32ksummaryattentionpairworld3v1.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29777
ARMS = (('factory25_FP32_efficient', original_attention.NAME),
        ('factory26_BF16_efficient', candidate_attention.NAME))
require, read_json, digest = cases.require, cases.read_json, cases.digest


def preflight(path):
    path = Path(path).resolve(); manifest = read_json(path)
    require(path == OUT / 'manifest.json' and manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['kind'] == 'long32k_summary_attention_two_arm_world3_parent_manifest_v1'
        and manifest['optimizer_steps'] == 0 and manifest['optimizer_admission'] is False
        and manifest['validation_only'] is True and manifest['canonical_matched_policy_qualified'] is False
        and manifest['thresholds_unchanged'] == cases.THRESHOLDS
        and manifest['head_chunk_size'] == 128 and manifest['allow_bf16_reduced_precision_reduction'] is False,
        'Exact two-arm validation-only no-update scope required')
    req = manifest['resource_request']
    require(req['physical_gpu_indices'] == [2, 3, 4]
        and req['gpu_uuids'] == [row[1] for row in controls.EXPECTED_GPUS]
        and req['ports'] == [PORT] and req['cpu_threads'] == 12
        and req['host_ram_peak_gib_estimate'] == 112 and req['host_ram_reserve_gib'] == 16
        and req['timeout_seconds'] == 3600 and req['timeout_stop_seconds'] == 30
        and req['docker_slots'] == 0, 'Exact bounded three4090 resources required')
    pins = manifest['source_sha256']
    for relative in pins: cases.pinned(ROOT / relative, pins)
    for source in (__file__, binding.__file__, factory.__file__, candidate_attention.__file__, original_attention.__file__):
        cases.pinned(source, pins)
    proof = read_json(cases.pinned(cases.HASH_PROOF, pins)); stat = (ROOT / proof['model_path']).stat()
    require(proof['actual_full_sha256'] == cases.CHECKPOINT_SHA and
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) ==
        tuple(proof[key] for key in ('device', 'inode', 'size_bytes', 'mtime_ns')), 'Canonical checkpoint changed')
    review = read_json(cases.pinned(manifest['independent_source_review']['path'], pins))
    require(digest(manifest['independent_source_review']['path']) == manifest['independent_source_review']['sha256']
        and review['kind'] == 'gemma_tiled_efficient_training_v9_independent_CPU_source_review_v1'
        and review['status'] == 'pass'
        and review['attention_helper_sha256'] == digest(candidate_attention.__file__)
        and review['factory26_sha256'] == digest(factory.__file__), 'Focused new attention source review required')
    evidence, segments = binding.validate(manifest['actual_postcompaction_evidence'], pins)
    require(evidence['actual_compactions'] > 0 and evidence['validation_only'] is True
        and len(segments) == evidence['postcompaction_calls'] and segments
        and all(segment['resum_segment_index'] > 0 for segment in segments), 'Complete real postcompaction cases required')
    return manifest, evidence, segments


def run(path):
    manifest, evidence, segments = preflight(path)
    import torch
    import torch.distributed as dist
    import qat_full_update as old
    import qat_bf16_softcap_logprobs_v1 as scoring
    from learner_suffix_discriminator_v2 import atomic_new_json
    original = controls.previous.prior.controls
    controls.loader.require_loader_scope(original.BASE)
    admission = read_json(OUT / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True and admission['manifest_sha256'] == digest(path), 'Root admission required')
    deadline = time.monotonic() + 30
    while not (OUT / 'parent_owned_v1.json').exists() and time.monotonic() < deadline: time.sleep(.1)
    FunctionType(original.original_owner_gate.__code__, {**original.__dict__, 'UNIT': UNIT, 'RUN_ID': IDENT})(
        manifest, read_json(OUT / 'parent_owned_v1.json'))
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic(); prior_precision = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'validation_only': True, 'optimizer_steps': 0, 'optimizer_admission': False,
        'canonical_matched_policy_qualified': False, 'thresholds_unchanged': cases.THRESHOLDS,
        'head_chunk_size': 128, 'allow_bf16_reduced_precision_reduction': False,
        'actual_postcompaction_evidence': manifest['actual_postcompaction_evidence']}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        policy = factory.make_policy(original.BASE)  # Registers both arms before FSDP; identical base/native hooks.
        policy, _ = controls.loader.init_policy(policy, original.BASE)
        policy.eval()
        require({id(policy.config), *(id(layer.self_attn.config) for layer in policy.text_model.layers)} == {id(policy.config)},
            'All60 attention layers must share exactly the switched config')
        parameters = {name: id(value) for name, value in policy.named_parameters()}
        fingerprints = old.frozen_base_fingerprints(policy)
        atomic_new_json(OUT / f'rank_{rank}_model_loaded.json', {**metadata, 'elapsed_seconds': time.monotonic() - started})
        phases = {}
        with torch.no_grad():
            for phase, backend in ARMS:
                policy.config._attn_implementation = backend
                all_actual, all_expected, rows = [], [], []
                for case in segments:
                    ids = torch.tensor(case['prompt'] + case['generated'], dtype=torch.long, device='cuda')
                    positions = torch.tensor(case['action_positions'], dtype=torch.long, device='cuda')
                    hidden = policy(ids[None]).squeeze(0)
                    actual = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                        chunk_size=128, softcap=policy.config.final_logit_softcapping).tolist()
                    row = {key: case[key] for key in ('segment_index', 'resum_segment_index', 'native_request_id', 'external_request_id')}
                    row.update(prompt_tokens=len(case['prompt']), action_tokens=len(case['generated']), combined_tokens=len(ids),
                        learner_scores=actual, original_actor_raw_scores=case['server_scores'],
                        parity=cases.parity_metrics(actual, case['server_scores']))
                    rows.append(row); all_actual.extend(actual); all_expected.extend(case['server_scores'])
                    atomic_new_json(OUT / f'rank_{rank}_{phase}_segment_{case["segment_index"]}.json', {**metadata, **row})
                    del hidden, ids, positions
                require(len(all_actual) == evidence['postcompaction_actions'], 'Every real postcompaction action required')
                old.assert_frozen_base(policy)
                require(parameters == {name: id(value) for name, value in policy.named_parameters()}
                    and old.frozen_base_fingerprints(policy) == fingerprints, 'Parameters or frozen sentinels changed')
                phases[phase] = {'segments': rows, 'all_postcompaction_actions': len(all_actual),
                    'all_action_parity': cases.parity_metrics(all_actual, all_expected),
                    'every_call_gate_passed': all(row['parity']['fixed_gate_passed'] for row in rows),
                    'parameter_objects_and_frozen_sentinels_unchanged': True}
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata, 'status': 'complete_actual_postcompaction_two_arm_validation_replay',
            'model_loads': 1, 'phases': phases, 'actual_compactions': evidence['actual_compactions'],
            'elapsed_seconds': time.monotonic() - started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'scope': 'All actions after every accepted genuine summary, exact original raw behavior, same base parameters; two attention arms. Validation only; no engineering acceptance or optimizer.'})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior_precision
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true'); args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
