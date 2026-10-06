"""Actual eight saved hidden rows through only the tied head on three5090s."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType
import actor_compiled_qknorm_rope_cuda_v1 as controls

ROOT = controls.ROOT
IDENT = 'GENUINEOUTLIERCOMMONHEAD5090V1'
UNIT = 'grpo-lab-genuineoutliercommonhead5090v1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
HEAD_KEY = 'model.language_model.embed_tokens.weight'
gate = FunctionType(controls.gate.__code__, {**controls.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})


def head_details(rows, targets, head, batch_size, softcap):
    import torch
    import qat_bf16_softcap_logprobs_v1 as scoring
    if batch_size == 128:
        states, labels = rows.repeat(16, 1), targets.repeat(16)
    else:
        states, labels = rows, targets
    logits = torch.cat([head(part) for part in states.split(batch_size)], dim=0)
    raw = logits.gather(1, labels[:, None]).squeeze(1).float()
    if softcap is not None:
        logits = torch.tanh(logits/softcap)*softcap
    capped = logits.gather(1, labels[:, None]).squeeze(1).float()
    normalizer = torch.logsumexp(logits.float(), dim=-1)
    direct = torch.log_softmax(logits.float(), dim=-1).gather(1, labels[:, None]).squeeze(1)
    ids = torch.cat((labels.new_zeros(1), labels))
    positions = torch.arange(1, len(labels)+1, device=rows.device)
    scores = scoring.selected_logprobs(states, head, ids, positions, chunk_size=batch_size, softcap=softcap)
    if not torch.isfinite(logits).all() or not torch.isfinite(scores).all():
        raise RuntimeError('Common head produced nonfinite full-vocabulary scores')
    return {'head_batch_rows': batch_size, 'padding_rows': len(states)-8,
        'raw_target_logits': raw[:8].tolist(), 'softcapped_target_logits': capped[:8].tolist(),
        'full_vocabulary_logsumexp': normalizer[:8].tolist(), 'selected_scores': scores[:8].tolist(),
        'direct_full_logits_selected_scores': direct[:8].tolist(),
        'direct_vs_frozen_scorer_max_abs': float((direct[:8]-scores[:8]).abs().max()),
        'full_vocabulary_size': logits.shape[-1]}


def difference(left, right):
    delta = [abs(a-b) for a, b in zip(left, right)]
    return {'exact_equal': left == right, 'mean_abs': sum(delta)/len(delta), 'max_abs': max(delta), 'deltas': delta}


def run():
    manifest = gate()
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    proof = json.loads((ROOT / manifest['checkpoint_full_hash_proof']).read_text())
    stat = (BASE / 'model.safetensors').stat()
    if (proof['actual_full_sha256'] != '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
            or (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != tuple(proof[k] for k in ('device', 'inode', 'size_bytes', 'mtime_ns'))):
        raise RuntimeError('Existing full QAT hash proof and fresh stat differ')
    saved = torch.load(ROOT / manifest['head_rows_source'], map_location='cpu', weights_only=True)
    if saved['head_rows'].shape != (8, 5376) or saved['head_rows'].dtype != torch.bfloat16 or saved['action_indices'] != list(range(200, 208)):
        raise RuntimeError('Exact saved outlier rows required')
    rank = int(os.environ['LOCAL_RANK'])
    expected = [identities.EXPECTED_GPUS[i] for i in (0, 1, 5)]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    verify = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})
    torch.cuda.set_device(rank)
    identity = verify(rank)
    if torch.cuda.device_count() != 3 or manifest['resource_request']['gpu_uuids'] != [row[1] for row in expected]:
        raise RuntimeError('Three exact campaign5090 GPU UUIDs required')
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'optimizer_admission': False, 'actor_hidden_rows_available': False,
        'full_model_loaded': False, 'model_tensor_keys_loaded': [HEAD_KEY],
        'checkpoint_full_hash_recomputed': False, 'head_rows_source': manifest['head_rows_source'],
        'action_indices': saved['action_indices'], 'targets': manifest['target_ids']}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        with safe_open(BASE / 'model.safetensors', framework='pt', device=f'cuda:{rank}') as reader:
            weight = reader.get_tensor(HEAD_KEY)
        if weight.shape != (262144, 5376) or weight.dtype != torch.bfloat16:
            raise RuntimeError('Actual tied BF16 nonquantized head shape/dtype differs')
        rows = saved['head_rows'].to(device=rank)
        targets = torch.tensor(manifest['target_ids'], dtype=torch.long, device=rank)
        head = lambda states: F.linear(states, weight)
        experiments = {}
        with torch.no_grad():
            for reduced in (True, False):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
                for batch in (1, 8, 128):
                    experiments[f'reduced_{reduced}_M{batch}'] = head_details(rows, targets, head, batch, 30.)
            torch.cuda.synchronize(rank)
        baseline = experiments['reduced_False_M8']['selected_scores']
        comparisons = {name: difference(value['selected_scores'], baseline) for name, value in experiments.items()}
        reference = json.loads((ROOT / manifest['original4090_head_scores']).read_text())
        prior = [reference['learner_scores'][index] for index in saved['action_indices']]
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'actual_common_hidden_head_only_comparison_complete', 'experiments': experiments,
            'vs_common_5090_reducedFalse_M8': comparisons,
            'historical_4090_same_saved_rows_scores': prior,
            'vs_historical_4090': {name: difference(value['selected_scores'], prior) for name, value in experiments.items()},
            'actor_raw_scores': [reference['actor_raw_scores'][index] for index in saved['action_indices']],
            'actor_hidden_rows_unknown': True, 'hardware_exact_equivalence_assumed': False,
            'elapsed_seconds': time.monotonic()-started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'policy_numerical_qualified': False})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original


if __name__ == '__main__':
    run()
