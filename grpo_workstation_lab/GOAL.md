## User confirmation — 2026-10-04

Complete six training iterations with six fresh independently reset rollouts per iteration (36 total). Count genuine zero-variance iterations separately from nonzero optimizer updates. After establishing the first strict update/export/synchronization/fresh-resume cycle, demonstrate at least 50% less elapsed time against the working baseline on the same workload. These are required deliverables; component speedups and predicted reductions do not satisfy the elapsed-time target.

# Goal

Find the fastest reliable way to improve externally verified SRE task performance per unit of this workstation's time with the existing local Gemma 4 31B QAT W4A16 checkpoint, frozen base weights, rank-32 LoRA, and GRPO groups of six independently executed attempts from equivalent task states.

Train and qualify ordinary and compactor calls within **32,768 tokens combined for input, reasoning and output**, as requested by the user on 2026-10-01. Count templates, tool schemas and special tokens inside that total. Reserve output dynamically as the smaller of the requested generation budget and 32,768 minus actual prompt tokens; compact before the prompt leaves no generation room. Training segments have the same 32,768-token total ceiling. A balanced 16,384-input plus 16,384-output call is the capacity boundary check. The prior 65,536 combined target is superseded and is no longer a required experiment. Support multi-call episodes with faithful compaction and correct segmented training. Compare correctness-qualified backend/resource candidates on complete-cycle cost and held-out learning quality. Preserve an untrained baseline, paired task protocol, objective details, checkpoint identity, exact token/behavior-probability records, and resume correctness. Report a Pareto set and an evidence-backed recommendation; if no candidate qualifies, report exact remaining blockers.

The competition dataset's `data/HARNESS_README.md` specifies vLLM `max_model_len=32768` on four L4 GPUs, counting prompt, reasoning and output together. Use [evaluation contract v2](configs/evaluation_contract_v2.json) for new runs; preserve the original frozen contract and historical experiment records. The pre-existing ReSum campaign used a 32,768-token total request budget, a separate BF16 checkpoint, and four rollouts per group; its artifacts do not satisfy this lab's model, K=6, or context gates.

## Completion evidence

- Readable and machine-readable inventory of model, tasks, hardware, processes, and software.
- Frozen evaluation contract and incident-family-aware train/validation/test separation, with no acting-model access to verifier patches.
- At least one complete real six-rollout, reward, rank-32 update, adapter synchronization, checkpoint/resume, and evaluation cycle on the specified checkpoint; each candidate's deviations are explicit.
- Target-length input/output and compaction correctness gates for any final compliant recommendation.
- Bounded comparative experiments where feasible, including failed arms, wall-time and GPU-type costs, held-out uncertainty, reliability, and exact commands.
- Final report grounded in saved evidence, with limitations and a working fallback.
