# NATURAL17 exact-action learner replay CPU candidate

**Independent prelaunch review required. No GPU, Docker, systemd, model load, or optimizer step was run by this candidate.** The versioned adapter binds the exact saved NATURAL17 1,302 prompt and 183 generated IDs, all 183 finite raw selected scores, neutral sampling scores, terminal token 50, original HTTP request/response hashes, zero-adapter service configuration, and before/after PP attestation. It rejects the old APV3 serving-score substitution: NATURAL17 has identical IDs to APV3 but different raw scores (archived CPU comparison mean 0.006274 and maximum 0.169699 nat). The manifest pins the NATURAL17 files, model/config/tokenizer/template, frozen parity contract, replay and learner sources, and all six GPU UUIDs.

The adapter delegates to the previously executed `replay_v3_first.py` six-rank root-FSDP scorer, changing only its process-local input/manifest binding. It retains exact local packed-QAT base hash verification, rank-32/alpha-64 q/v zero LoRA, frozen base, math SDPA, Gemma 4 softcap 30, full 1,485-ID forward, all 183 selected action scores, four fixed prefix/suffix checks, six rank receipts and no-update summary. The unchanged frozen gate is mean absolute ≤0.02 nat and maximum absolute ≤0.10 nat on **every** rank, plus the same sampled suffix limits. A failed gate writes diagnostic arrays and then fails the job; it cannot authorize an optimizer. This single first-action test cannot satisfy the other v3 cases, nonzero-adapter arm, K=6 GRPO, or 65,536-token context gate.

The external controls plan proposes one exclusive GPU0–5 lease, 900-second hard cap, 22/20-GiB allocator caps for 5090/4090 ranks, ≥2-GiB physical free per card, 16 CPU threads, 120-GiB host RAM estimate plus 40-GiB reserve, zero swap, no Docker/port, and five-second telemetry. The new monitor checks the frozen plan and actual lease source snapshot, binds the live unit invocation/cgroup, records all six selected GPU workers in that cgroup, checks free GPU memory and host pressure, and stops only the same invocation after a resource fault, a 600-second load stall, a 120-second forward stall, or the hard deadline. It demands all six rank files and terminal summary. These are proposed controls, **not observed runtime outcomes**. Parent must separately launch and reconcile monitor/telemetry units, then review exact terminal and resource receipts.

CPU checks:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_learner_replay_v1 -v
Ran 9 tests — OK
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/natural17_learner_replay_v1.py --output-dir /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY1 --dry-run
prompt_tokens=1302, generated_tokens=183, terminal_token_id=50, optimizer_step=false
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/natural17_learner_replay_monitor_v1.py --dry-run
exit 0; frozen manifest SHA verified
```

Tests mutate saved-file copies and repin their hashes to prove the semantic gate independently rejects a changed action token, removed terminal token, nonfinite raw score and wrong service unit. Other tests reject a source-hash mismatch, relaxed numerical bound, optimizer/qualification flag and foreign invocation stop. No CPU test models actual six-rank execution or monitor process races; independent review and a fresh lease/GPU/host reconciliation are required before any heavy launch.

Frozen SHA256:

| File | SHA256 |
|---|---|
| `adapters/natural17_learner_replay_v1.py` | `b7cb97d3d6b9f34dbb6c9127a8958c9b8ff682a464e2502a8da8909cff72b689` |
| `orchestration/natural17_learner_replay_monitor_v1.py` | `dddaf4d3e41aea5047ec0266f739589a94aaf4118407949ea5ad8dbe2d0f2c47` |
| `tests/test_natural17_learner_replay_v1.py` | `40ae0f28c7aa07cf5ef29c045516f7755a1bc1bb30548ce80803af41c0a9d24e` |
| `experiments/NATURAL17LEARNERREPLAY1/manifest.json` | `9c32dd0a1a6375fc85ab99ba35644a3a4d2a6756eb7af089e8cb4f9b85cd581a` |
| `experiments/NATURAL17LEARNERREPLAY1/external_controls_plan.json` | `9b4aa0002f9a181acc0431a602a98b708a4aad1476754efef880eaeaa64ca416` |
