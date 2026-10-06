"""Synthetic 32k capacity diagnostic on the existing BF16 rank32 policy.

This cannot qualify serving parity, GRPO rewards, an update, or a pilot.
Actual CUDA execution requires a separately reviewed original six GPU lease.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import traceback

import torch
import torch.distributed as dist

import qat_bf16_recomputed_policy_v2 as factory
import qat_bf16_softcap_logprobs_v1 as scoring
import qat_full_update as old
from qat_backward_probe import gradient_audit
from qat_load_probe import require_lease, verify_rank_gpu
from learner_suffix_discriminator_v2 import atomic_new_json

ROOT, BASE = old.ROOT, old.BASE
TOKENS, PROMPT_TOKENS, OUTPUT_TOKENS = 32768, 16384, 16384
RUN_ID = "BF16CONTEXT32KBACKWARD1"
OUT = ROOT / "grpo_workstation_lab/experiments" / RUN_ID
MANIFEST = OUT / "manifest.json"


def diagnostic_inputs(config, device):
    ids = torch.arange(TOKENS, device=device, dtype=torch.long) % 256 + 42
    ids[0] = config.bos_token_id
    if ids.max().item() >= config.vocab_size:
        raise ValueError("Synthetic diagnostic IDs exceed the actual vocabulary")
    return ids, torch.arange(PROMPT_TOKENS, TOKENS, device=device, dtype=torch.long)


def forward_backward(policy, ids, positions):
    if ids.numel() != TOKENS or positions.numel() != OUTPUT_TOKENS:
        raise ValueError("Capacity requires exactly16384prompt plus16384action tokens")
    # The frozen learner already uses pageable CPU activation storage.
    with old.activation_storage_context("cpu"):
        hidden = policy(ids.unsqueeze(0)).squeeze(0)
        scores = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
            chunk_size=128, softcap=policy.config.final_logit_softcapping)
        loss = -scores.float().mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite synthetic diagnostic loss")
    loss.backward()
    return loss.detach().float().item()


def execution_gate():
    require_lease(BASE)
    manifest = json.loads(MANIFEST.read_text())
    if (manifest.get("id") != RUN_ID or manifest.get("synthetic_capacity_only") is not True
            or manifest.get("sequence_tokens") != TOKENS or manifest.get("optimizer_steps") != 0):
        raise RuntimeError("Exact32k capacity manifest differs")
    for relative, expected in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Capacity source changed: {relative}")
    admission = json.loads((OUT / "parent_admission_v1.json").read_text())
    # Root writes the original systemd launch owner after its launch returns.
    # Wait for that receipt before any CUDA context or model loading.
    owner_path = OUT / 'parent_owned_v1.json'
    deadline = time.monotonic() + 30
    while not owner_path.is_file() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = json.loads(owner_path.read_text())
    if (admission.get("manifest_sha256") != hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
            or owner.get("invocation_id") != os.environ.get("INVOCATION_ID")
            or not Path("/proc/self/cgroup").read_text().strip().endswith("/grpo-lab-bf16context32kbackward1.service")):
        raise RuntimeError("Original capacity admission or cgroup differs")
    if int(Path(f"/proc/{owner['main_pid']}/stat").read_text().rsplit(')',1)[1].split()[19]) != owner['main_start_ticks']:
        raise RuntimeError('Original capacity launcher PID start changed')
    report = ROOT / admission["review_path"]
    decision = json.loads(report.read_text())
    if (hashlib.sha256(report.read_bytes()).hexdigest() != admission["review_sha256"]
            or decision.get("approval_marker") != "APPROVED_BF16_CONTEXT32K_BACKWARD_V1"
            or decision.get("manifest_sha256") != admission["manifest_sha256"]):
        raise RuntimeError("Exact independent capacity approval differs")
    return manifest


def run():
    manifest = execution_gate()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    identity = verify_rank_gpu(rank)
    if torch.cuda.device_count() != 6:
        raise RuntimeError("Exactly six selected devices are required")
    started = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    metadata = {"rank": rank, **identity, "worker_pid": os.getpid(),
        "worker_start_ticks": int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        "invocation_id": os.environ["INVOCATION_ID"], "sequence_tokens": TOKENS,
        "prompt_tokens": PROMPT_TOKENS, "action_tokens": OUTPUT_TOKENS,
        "source_sha256": manifest["source_sha256"], "synthetic_capacity_only": True,
        "serving_parity_qualified": False, "GRPO_update_qualified": False, "optimizer_steps": 0}
    try:
        policy = factory.make_policy(BASE)
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        policy, _ = factory.init_policy(policy, BASE)
        if any(p.dtype != torch.bfloat16 for p in policy.parameters()):
            raise RuntimeError("Actual base or adapter dtype differs from BF16")
        policy.train()
        before = old.frozen_base_fingerprints(policy)
        ids, positions = diagnostic_inputs(policy.config, torch.device('cuda',rank))
        torch.cuda.reset_peak_memory_stats(rank)
        torch.cuda.synchronize(rank)
        forward_started = time.monotonic()
        atomic_new_json(OUT / f'rank_{rank}_before_backward.json', {**metadata,'elapsed_load_seconds':forward_started-started})
        loss = forward_backward(policy,ids,positions)
        torch.cuda.synchronize(rank)
        gradients = gradient_audit(policy)
        old.assert_frozen_base(policy)
        if old.frozen_base_fingerprints(policy) != before:
            raise RuntimeError("Frozen base sentinels changed during synthetic backward")
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,'status':'synthetic_capacity_backward_pass',
            'loss':loss,'gradients':gradients,'backward_cycle_seconds':time.monotonic()-forward_started,
            'elapsed_total_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(rank),
            'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata,'status':'diagnostic_failed',
            'error':traceback.format_exc(limit=12),'elapsed_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(rank)})
        raise
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        policy = factory.make_policy(BASE)
        print(json.dumps({'sequence_tokens':TOKENS,'prompt_tokens':PROMPT_TOKENS,'action_tokens':OUTPUT_TOKENS,
            'base_parameter_dtype':str(next(policy.parameters()).dtype),'all_parameters_meta':all(p.is_meta for p in policy.parameters()),
            'synthetic_capacity_only':True,'CUDA_initialized':torch.cuda.is_initialized(),'optimizer_steps':0}))
    else:
        run()


if __name__ == '__main__':
    main()
