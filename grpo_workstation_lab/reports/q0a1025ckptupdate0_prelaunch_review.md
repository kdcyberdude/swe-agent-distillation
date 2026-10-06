# Q0A1025CKPTUPDATE0 independent CPU prelaunch review

**Verdict: conditional PASS for one bounded synthetic diagnostic; no GPU authorization by reviewer.** The parent must independently admit free GPUs 0–5 after TRACE3 is terminal/reconciled, verify zero swap and the stated RAM/disk/VRAM headroom, and launch only the frozen lease and controls. No UPDATE0 GPU, Docker, or HTTP action occurred in this review.

## Frozen bytes and CPU evidence

| Artifact | SHA256 |
| --- | --- |
| `experiments/Q0A1025CKPTUPDATE0/manifest.json` | `0cdef3eebb344d0bd9a814fc9456e04b0d913e26b08ca8d11d74756f8bdc6baa` |
| `experiments/Q0A1025CKPTUPDATE0/external_controls_plan.json` | `46cd48f801bad4d5027f0912c784243b5fb9c40682afd9df3b2c08508e71facc` |
| `adapters/qat_attention_1025_ckpt_update_probe_v1.py` | `a14c219c21a05500b4e0aa5e1074cb4130783bfbb583d71ee8a5f3b6e1dcf9c8` |
| `orchestration/ckptupdate0_stall_monitor_v1.py` | `baea4083bb38ef9b1b181253a1374ecaa980e4cc53b2ef7435ea6a79378032e5` |

I independently recomputed all 26 manifest source pins, both installed Transformers pins, six CKPT1 forward receipt hashes and six CKPTBACK0 backward receipt hashes: all match. The prior CKPTBACK0 terminal audit passed narrowly for a synthetic 1,025-token backward with no optimizer step. UPDATE0 output contains only rationale, manifest and plan. Focused tests: `pytest -q grpo_workstation_lab/tests/test_qat_attention_1025_ckpt_update_probe_v1.py grpo_workstation_lab/tests/test_ckptupdate0_stall_monitor_v1.py` → **9 passed**. `/usr/bin/python3 grpo_workstation_lab/orchestration/ckptupdate0_stall_monitor_v1.py --preflight` → `ready: grpo-lab-q0a1025ckptupdate0.service`. These are CPU checks, not a model-load or update result.

## Contract review

The wrapper rejects a changed checkpoint path, phase, output root, deadline, prior manifest/receipt, or existing checkpoint/partial directory before CUDA setup. It reuses the pinned CKPTBACK0 forward/backward path with 1,025 IDs, positions 1,023/1,024, math-only SDPA, explicit root all-ones input mask, 50 sliding and 10 causal full layers, softcap 30, observed nonreentrant checkpointing, rank-32/alpha-64 q/v LoRA, frozen base, and 21/19-GiB allocator caps. It invokes the original aggregate gradient audit once, checks frozen-base gradients and sampled base fingerprints, clips the distributed aggregate adapter gradient norm, and attempts exactly one AdamW `1e-5` plus LambdaLR step. It requires adapter digest change, exports rank-32 adapter and per-rank optimizer/scheduler/Torch/CUDA/Python RNG state, perturbs an adapter weight, reloads, and compares exact 1,025-token selected scores and saved states in the same process. Failures in this update hook receive an fsynced `update_exception_rank_N.json` before the inherited teardown. No real incident, six-rollout GRPO objective, or optimizer resume after a process restart is tested.

The external plan freezes the resolved six-rank command, exact lease invocation, GPU unit, 900-second no-restart/zero-swap/control-group properties, 5-second telemetry, and exact monitor/telemetry `systemd-run` argv. The monitor binds the resolved GPU `launch.json` to the live MainPID, invocation and cgroup; checks all six physical GPUs while accepting the host's seventh GPU row; and stops only its owned unit on an exception, unsafe physical reserve, swap, identity failure, or 120-second lack of rank-local progress. It uses real layer/recompute and operation boundaries plus explicit aggregate-audit/AdamW/export/score/reload phase markers. CKPTBACK0's 110 registered LoRA-B hooks emitted **no runtime markers**, and this monitor does not count on them. A successful `--preflight` cannot attest a future live lease.

## Launch conditions and interpretation limits

Require a fresh exclusive GPU0–5 admission with per-index free VRAM at least `[25,25,23,23,23,25]` GiB, at least 40 GiB host available and 100 GiB disk free, zero swap, no conflicting GPU/Docker job, and the exact frozen manifest/plan/source hashes above. Start the GPU lease through the plan's `gpu_lease_command`; leave the lease runner's resolved `launch.json` untouched. Activate the frozen monitor and telemetry units before the critical phase, verify live identity, and reconcile all three units and the lease afterward. A new attempt needs a new artifact root; the wrapper intentionally rejects a reused checkpoint or partial directory.

The extra AdamW state, adapter export and selected-score reruns have not been measured at 1,025 tokens. Cap or physical-headroom OOM, a 120-second operation stall, or a failed exact reload is a valid failed diagnostic, not a reason to relax the gate or claim working training. Frozen-base fingerprints sample only three tensors; `requires_grad=false` and zero base gradients cover all base parameters, but the fingerprint is not a complete bytewise base comparison. The 5-second monitor and phase gates cannot exclude a shorter reserve dip. Successful same-process reload would establish only this synthetic step, not crash-resume or GRPO correctness.
