# Goal

Find the fastest reliable way to improve externally verified SRE task performance per unit of this workstation's time with the existing local Gemma 4 31B QAT W4A16 checkpoint, frozen base weights, rank-32 LoRA, and GRPO groups of six independently executed attempts from equivalent task states.

Train and qualify ordinary and compactor calls for up to 32,768 input tokens AND up to 32,768 generated output tokens in one call, including the combined 65,536-token case. Count templates, tool schemas, reasoning, and special tokens against the appropriate ceilings. Reserve output room dynamically when a call does not need the maximum. Support multi-call episodes with faithful compaction and correct segmented training. Compare correctness-qualified backend/resource candidates on complete-cycle cost and held-out learning quality. Preserve an untrained baseline, paired task protocol, objective details, checkpoint identity, exact token/behavior-probability records, and resume correctness. Report a Pareto set and an evidence-backed recommendation; if no candidate qualifies, report exact remaining blockers.

The competition dataset's `data/HARNESS_README.md` specifies vLLM `max_model_len=32768` on four L4 GPUs. That is evidence about the competition harness, not qualification of the user's 65,536-token combined target. The pre-existing ReSum campaign used a 32,768-token total request budget, a separate BF16 checkpoint, and four rollouts per group; its artifacts do not satisfy this lab's model, K=6, or context gates.

## Completion evidence

- Readable and machine-readable inventory of model, tasks, hardware, processes, and software.
- Frozen evaluation contract and incident-family-aware train/validation/test separation, with no acting-model access to verifier patches.
- At least one complete real six-rollout, reward, rank-32 update, adapter synchronization, checkpoint/resume, and evaluation cycle on the specified checkpoint; each candidate's deviations are explicit.
- Target-length input/output and compaction correctness gates for any final compliant recommendation.
- Bounded comparative experiments where feasible, including failed arms, wall-time and GPU-type costs, held-out uncertainty, reliability, and exact commands.
- Final report grounded in saved evidence, with limitations and a working fallback.
