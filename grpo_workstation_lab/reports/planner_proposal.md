# Planner proposal: QAT rank-32 K=6 GRPO

Updated 2026-09-28. **Status: proposal, no lab GPU execution.** This plan targets
`models/gemma-4-31b-it-qat-w4a16-ct` and the lab's 65,536-token combined call.
The existing BF16 ReSum campaign remains separate.

## Evidence that changes the first experiment

| Observation | Evidence | Consequence |
| --- | --- | --- |
| The requested QAT checkpoint is local, one 22G safetensors file plus config/tokenizer/template. | `find models/gemma-4-31b-it-qat-w4a16-ct -maxdepth 2 -type f`; `du -sh models/gemma-4-31b-it-qat-w4a16-ct` | Bind all QAT loads to this path and record file hashes. Never copy or redownload it. |
| Current QAT vLLM entrypoint defaults to PP=3 on physical GPUs 0,1,5; LoRA serving must explicitly set `--max-lora-rank 32`. | `benchmarks/serve_model.py:18-24,88-130` | Reuse this serving route, with leased GPUs and a separately qualified 65,536-token limit. |
| Local generation defaults include `top_k=64`, `top_p=.95`, temperature 1. | `models/gemma-4-31b-it-qat-w4a16-ct/generation_config.json` | Record effective sampler settings. Raw model logprobs are not probabilities of the filtered sampler; choose and validate an objective before collection. |
| Existing segmented trainer hardcodes BF16 checkpoint/precision and K=4 defaults. | `benchmarks/resum_training.py:168-192,1777-1867` | Its tests and memory techniques are leads only. A QAT-specific loader and six-rollout contract are required. |
| Runner uses task snapshots and a grader in Docker. | `benchmarks/run_one.py:41-80,507-565`; canonical IDs in `benchmarks/task_ids.json` | Adapt its reset, trajectory capture, and verifier. Preserve isolated snapshots and never expose hidden tests to the actor. |
| Older BF16 run reached a parity gate; old `top_k=64` rollouts were invalid for on-policy ratios. | `benchmarks/resum_experiment_plan.md` final section | Require zero and nonzero adapter parity, sampling audit, and fresh QAT rollouts. |
| The lab-start status is stale after a host reboot. At this recheck, the BF16 service is inactive, the QAT 4090 service is failed, and GPUs 0–5 report 18–193 MiB used. | `systemctl --user is-active resum-bf16-rich-4079-topk0-v1.service gemma-swe-resum-extension@4090.service`; `nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader` at 2026-09-28 15:28 UTC | The first QAT probe can be scheduled after parent reconciliation of PIDs, server sockets, Docker containers, and leases. Low sampled VRAM use alone is not a lease. Do not restart or alter older services here. |

The QAT file size does **not** prove compressed training is supported. QAT
training may dequantize checkpoint weights; that representation must reconstruct
the same effective weights and pass module, logit, and gradient parity. No
training backend has passed that gate yet.

## Dependency graph and adaptive queue

```mermaid
flowchart LR
  D0[Inventory and live-process reconciliation] --> E0[Freeze evaluator contract and splits]
  D0 --> Q0[QAT module/quantization and kernel gate]
  D0 --> H0[Measured resource envelope]
  E0 --> R0[Six fresh QAT base rollouts, exact capture]
  Q0 --> T0[Rank-32 QAT update/export/resume, short]
  H0 --> R0
  H0 --> T0
  R0 --> C0[One synchronous real K=6 GRPO cycle]
  T0 --> C0
  C0 --> X0[Progressive 8K, 32K, combined 65,536 call and compaction]
  X0 --> B0[Qualified engine and layout comparisons]
  B0 --> P0[Matched-cost pilots]
  P0 --> F0[Replicated held-out finalist]
```

`E0`, CPU-level QAT inspection, and existing-result analysis can overlap with
any leased GPU work. `R0` and `T0` may use disjoint leased GPU sets once parent
reconciliation confirms the current idle snapshot. `C0` is synchronous: collect one immutable policy version,
freeze it, train, export, then evaluate the new version. The queue in
`configs/experiment_queue.json` records parent, controlled change, budget,
resources, gates, and next action. Dependencies are gates, not a promise to
execute every arm.

### Bounded stages

- **A, qualification:** Freeze splits/objective; inspect real QAT quantization
  modules; audit forward/backward and selected-token logprob gradients at short
  lengths on *each* architecture. Then collect one K=6 QAT task group with six
  distinct clean resets and equal policy version, grade all six, and run one
  update only if the group has valid behavior probabilities. Choose a task
  before seeing its new outcomes; zero-variance groups are retained and may
  trigger a predeclared second task. Capture an untrained adapter baseline.
- **B, backend shortlist:** Compare the existing thin custom trainer route,
  one framework stack with native QAT load if verified (TRL/PEFT or ms-swift),
  and a distributed engine (verl or OpenRLHF). These are **hypotheses**, not
  installed or compatible stacks. Test tiny checkpoint-faithful load, gradients,
  export, and exact objective before full task collection. A failure is recorded
  and can prune the arm. Do not install all candidates speculatively.
- **C, layout and memory:** On qualified engines, compare PP serving on 5090s
  with phase-shared learner, separate learner/rollout partitions, and legal
  sharding/offload variants. Derive degrees from actual model and backend.
  Include setup, transitions, PCIe/host pressure, and reserved idle GPUs.
- **D, learning pilot:** Fresh independent initial adapters and optimizer
  states; same QAT model, rank 32, K=6, task families, objective, and context
  protocol. First compare one learning rate and effective batch at matched
  workstation time; widen only after a bottleneck or numerical issue is
  measured. Warm starts are a distinct arm.
- **E, evaluation:** Replicate finalists on family-held-out tasks. Rank
  correctness-qualified speed, held-out quality at matched cost, and
  reliability separately; report a Pareto set. No quality winner from a
  one-update smoke or reduced-context result.

### Promotion, pruning, and stop rules

Promote to a real update only after: checkpoint hash match; base frozen;
rank-32 matrices have finite nonzero gradients and change; attention and
selected-token logprobs agree with a trusted reference; zero and nonzero
adapter serving/training parity; behavior-policy probability semantics fixed;
K=6 independent state reset and reward completeness; and bounded resource
headroom. Every failed check remains an artifact.

Promote to a **compliant final** only after a complete genuine task cycle at
the 32,768-input + 32,768-output ceiling, including generation, replay,
reward, backward, update, adapter sync, checkpoint/resume, and compaction.
Short sequences are diagnostics. Prune after two identical deterministic
compatibility failures with no concrete repair, any uncontrolled memory/swap
pressure, or a repeated parity failure that cannot be localized within the
stage budget. Stop a group on the declared task timeout; count it as an
attempt and never cherry-pick replacement rollouts.

Initial **planning caps**, not measurements: CPU-only inspection 2 h; short
GPU compatibility probe 20 min/arm, one retry after a specific fix; one
six-rollout collection at most 6 episodes and 2 h per episode; first update
at most 4 h; progressive context stress 30 min per length before the expensive
combined case; backend comparison 2 h/qualified arm; pilot at most 12 groups
and 24 h per promoted arm. Parent must revise from actual measured episode,
reset, and memory costs. No job may use a GPU without a UUID lease or run
through an occupied group.

## First executable QAT cycle, conditional commands

The current repository has **no verified QAT training command**. The
implementer should put a thin adapter under `grpo_workstation_lab/adapters/`
that reuses `run_one.py` reset/grader and proven arithmetic, while replacing
BF16-only loader/provenance gates. Its CLI should expose `preflight`,
`collect`, `prepare`, `train-step`, `export-check`, and `evaluate`; resolve all
flags into the registry before launch. The parent schedules only after
evaluator contract and leases are frozen. Proposed logical sequence:

1. `preflight`: hash checkpoint/tokenizer/template; inspect quantized modules,
   train/serve representations, rank-32 q/v (or other explicitly tested)
   targets, kernel/backward and selected-logprob parity on 4090 and 5090.
2. Start a leased QAT vLLM server through `benchmarks/serve_model.py` with
   `--enable-lora --max-lora-rank 32` and an actual 65,536-token request
   capacity; audit effective sampling and exact token/logprob capture.
3. `collect`: six clean attempts of one preselected task with immutable base
   policy, K=6, seeds recorded, initial snapshot hash recorded. Grade all six
   with `run_one.py`'s verifier; keep infrastructure failures separately.
4. `train-step`: group-normalize final reward, broadcast advantage to all
   calls, weight original episodes equally, mask tool outputs and copied
   summaries, train each action under its pre-action context, use a recorded
   clipped surrogate/KL/reduction, then export and reload adapter.
5. `evaluate`: paired fresh task attempts on base and updated adapter; save
   update timing, GPU type seconds, and all phase and summary costs. Resume
   from checkpoint and verify no duplicated update.

This is a specification for implementation, **not a runnable recipe**. The
existing QAT server command for a future leased 5090 group is:

```bash
benchmarks/agent-env/bin/python benchmarks/serve_model.py gemma-4-31b-it-qat-w4a16-ct --gpus 0,1,5 --parallel-mode pp --parallel 3 --max-model-len 65536 --enable-lora --max-lora-rank 32 --port 8012
```

It has not been run or qualified at 65,536 in this lab; the port and physical
GPU mapping must be reconciled first. The previous ReSum command
`benchmarks/resum_training.py train-step` cannot be used unchanged for QAT/K=6.

## Scheduler contract

Every proposed heavy job must declare GPU UUIDs and physical indices, per-GPU
peak/reserve GiB, CPU threads, host RAM and swap reserve, disk quota and free
space, network/port use, Docker slots, expected PCIe/host offload pressure,
dependencies, owner, heartbeat/PID/process group, timeout, cleanup and artifact
paths. Leases are atomic, persistent, and reconciled against live processes
after restart. Discovery concurrency may overlap nonconflicting work;
measurement mode excludes interfering jobs and logs all overlap. No evidence
supports a fixed six-GPU tensor-parallel degree or six simultaneous episodes.

## Adaptive decisions after first evidence

If compressed QAT backward is unsupported, test one checkpoint-faithful
dequantization route with parity and memory measurements; report exact failure
if it does not fit. If all six rewards match, retain that group as baseline
and select a second predeclared task from training split, still K=6. If raw
training/serving probabilities drift, diagnose tokenization, attention,
quantization, adapter, and sampler before updates. If compaction loses task
facts, compare fixed frozen-compactor and masked-summary variants without
mixing the compactor change into engine speed tests. If complete-cycle time is
dominated by environment wait, prioritize concurrent isolated episodes; if
by backward/offload, prioritize memory/layout work. Update the queue after
each gate with actual costs and reasons.
