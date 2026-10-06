# ReSum completion map after the renewed request

Status: **positive implementation and training work resumed; objective incomplete**. Earlier negative feasibility reports remain historical. This CPU audit changed no model, learner, dataset, verifier, GPU process, service or lease.

## Paper contract

The current paper is v3 (26 March 2026). Summaries define intervals; original query plus summary initializes continued reasoning. Environmental observations are masked. Normalize final rewards across the group and broadcast each advantage to every interval. The displayed objective averages intervals. A frozen off-the-shelf external LLM is allowed. Resource budgets persist across summaries. Appendix C deliberately avoids mandatory gaps/plans. Current v3 has Algorithm 1, no Algorithm 2; old A4 references belong to another version. Reference KL and numerical clipping values are not specified by the displayed objective. [Primary paper](https://arxiv.org/html/2509.13313#S3.SS3)

## Confirmed source-level issue

[qatrecomputed_engineering_update_v27.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qatrecomputed_engineering_update_v27.py:98) inherits [episode_segment_loss](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_full_update.py:195). Every complete call divides by `rollout.action_count * 6`. This gives equal whole-trajectory token averages. The compacted case needs interval weighting.

The repository already supplies [compaction_denominators](/home/kd/Desktop/proj/gemma_swe/benchmarks/resum_training.py:243) and [segment_loss](/home/kd/Desktop/proj/gemma_swe/benchmarks/resum_training.py:310). Retain exact per-call prompts as a memory strategy; group calls by `resum_segment_index`, sum policy tokens in that interval, and divide each call by **interval action count × total nonempty intervals**. This explicit tokenwise GRPO realization follows the repository's intended interval normalization; author code and the paper's internal segment-ratio token expansion were not verified.

Do not concatenate and retokenize prior tool JSON or reasoning: that can change the actual behavior conditioning. Each original sampled action is scored once; all prompt/tool/summary tokens remain masked. Existing [rollout_advantages](/home/kd/Desktop/proj/gemma_swe/benchmarks/resum_training.py:204) already uses population group normalization and broadcasts correctly.

## Actual six-attempt recount

Task **#19 rich_4070** is current TRAIN and legacy development-exposed. All 768 original acting calls and 229,372 action tokens remain represented. Original six collector errors are preserved; separate CPU recovery/source/native joins passed.

| Attempt | Reward | Nonempty intervals | Policy tokens per interval |
|---:|---:|---:|---|
| 0 | 0 | 5 | 16409, 10049, 15225, 15911, 3316 |
| 1 | 0 | 3 | 6584, 14027, 10658 |
| 2 | 0 | 3 | 12212, 13108, 2919 |
| 3 | 1 | 3 | 11565, 10223, 17655 |
| 4 | 0 | 4 | 12983, 16287, 10185, 585 |
| 5 | 0 | 3 | 19408, 8273, 1790 |

There are **21 intervals**, including initial intervals, from 15 commits. Rewards are `[0,0,0,1,0,0]`; advantages are `[-1/√5,-1/√5,-1/√5,√5,-1/√5,-1/√5]`. The last 585-action interval of attempt 4 would receive 19.56 times its old per-token coefficient under interval normalization. This is arithmetic from saved calls, not a measured update effect.

Recount streamed only action lengths and summary-source boundaries, checked captured interval identities, and reused original raw digests. It did not repeat the 284,994-pin verification of the large all-six binding report.

## Smallest necessary changes

### 1. Repair behavior/current scoring at the first actual divergent call

Compare unchanged factory25 and only the BF16 attention9/factory26 candidate on identical actual postcompaction token IDs. A positive prefix is diagnostic, then audit every action in the admitted K6 group. If it fails, inspect the earliest hidden-state/attention or RoPE boundary; do not repeat unchanged norm/head arms.

Verify: Recorded actual behavior scores remain immutable; mean absolute drift <=0.02 and max <=0.10 over the full admitted group before any optimizer update. Finite actual32768 backward on the selected factory; frozen base unchanged.

### 2. Use compaction-interval loss normalization in a thin learner

Group complete-call replay records by (task_id,rollout_id,resum_segment_index). Reuse compaction_denominators; each call loss divides by interval action-token count times total nonempty intervals. Preserve full exact HTTP prompts and count only newly generated action tokens. Derive audit counts from frozen input; bridge current evaluation_contract_v2 TRAIN roles and remove historical130/44754 and<=256-call restrictions only in the additive input-specific entry.

Verify: Unequal interval-length CPU example agrees with an independently written equal-interval objective; zero compaction reproduces old equal-trajectory weighting; all action tokens included exactly once. Preserve distributed world-size correction.

### 3. Repair demonstrated factual summary defects, then collect fresh faithful groups

Frozen external compactor selects source-grounded typed evidence; deterministic rendering distinguishes attempted commands, observed outcomes and unexecuted plans, preserving failed tests and destructive writes/restores. Preserve initial question plus committed summary and actual next-call join. Existing defective six-rollout captures remain diagnostic evidence, never rewritten.

Verify: Focused failing-summary cases are repaired; actual fresh compaction continues within32768; all fixed K6 attempts and unresolved/errors remain in denominator. No exhaustive semantic oracle required.

### 4. Finish an admitted update/export/fresh resume and same-workload elapsed comparison

Keep rank32/alpha64/BF16/frozen W4A16 base, exact old snapshot and neutral behavior controls. Run six genuine K6 training iterations (36 independent attempts as root confirmed), preserving zero-variance groups with no fake optimizer step. Export changed adapter, synchronize served identity, fresh-process optimizer/RNG restore and postcompaction score equality. Freeze baseline and optimized execution on the same prepared workload, objective, seed and complete-cycle scope; no shortened-workload speedup.

Verify: Successful real compacting update/export/resume; 36 original independent attempts represented. At least50% less elapsed versus frozen working baseline on identical work, including agreed load/capture/update/export/resume boundaries; paired heldout compaction-quality/cost pilot with all outcomes.


## Preserve existing evidence and controls

The old actual update/export/restore is a working engineering baseline: 130 calls, 44,754 actions, one step, changed BF16 adapter and exact all-six optimizer/RNG restore. It has zero compactions and failed actor/learner maximum score agreement (4.66124 versus 0.10). It cannot qualify compacted training. New code must derive frozen input counts instead of its historical130/44754 assertions and inherited256-call bound/old train split.

Candidate attention9/factory26 changes FP32 attention operands to BF16. Synthetic native2D mean output error improved, but native decode/prefill arithmetic remains nonexact and no actual group score qualification exists. Run a bounded first-divergence comparison before a whole-group positive audit; preserve original behavior logprobs. Norm/head-only repeated experiments are already exhausted. [Numerical evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/fresh_postcompaction_strict_replay_and_attention_cast_CPU_audit_v1.json)

The new root-assigned target is **six K6 iterations / 36 independent attempts** and **at least 50% less elapsed than a frozen working baseline on identical work**. Include agreed load/capture/update/export/resume boundaries and all outcomes. Different trajectory length, compaction threshold, masking, objective or request budget is not a same-workload speed comparison.

## Disclosed transfer scope

Gemma31B QAT W4A16, rank32 BF16LoRA, K6, LR1e-5 and SWE external repair rewards are user-constrained adaptations. These differ from the paper's models, G8, LR2e-6, batch64, four epochs and web QA/answer judging. An extractive frozen compactor does not reproduce the paper's distilled ReSumTool-30B dataset. The historical fresh group used128 maximum steps; `--tool-timeout-seconds60` sets a command timeout, not60 calls. Its successful grader reward despite step-limit termination differs from the paper's failure-on-budget-exhaustion rule.

Each request and replay case must fit **32768 combined tokens**, including schemas/templates/reasoning/output; total episode consumption may exceed one window across compaction. Preserve original task plus latest summary. No need for perfect semantic entailment or a finite-precision native-kernel derivative: repair demonstrated material summary defects, retain an explicit differentiable/STE-style frozen-base approximation, and verify actual scores and finite useful gradients.

A working locally transferred method needs the admitted real compacting update/export/fresh resume and paired heldout quality/cost pilot. It does not need a new web dataset or a full 9K-pair summarizer-distillation project. No quality gain or completed training is claimed by this audit.

[Machine-readable completion map](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/resume_paper_algorithm_completion_map_v1.json) contains exact code/evidence hashes and interval raw-source digests.
