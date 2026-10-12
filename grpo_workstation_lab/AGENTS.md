# Retained QAT training runtime

Apply the root instructions and, for optimization work, `benchmarks/training_perf/AGENTS.md`. The retained runtime includes `adapters/qat_bf16_recomputed_policy_v25.py`, its imported factory chain, and `adapters/qat_actor_native_marlin_linear_v4.py`. Older numbered modules in that chain are runtime dependencies. Historical launchers, experiment configurations, reports, and PLAN/STATUS logs remain local artifacts rather than supported entrypoints in a fresh clone.

## Durable lab contract

- The original lab workload uses the local Gemma 4 31B QAT W4A16 checkpoint, frozen base weights, rank-32 LoRA, and GRPO groups of six independently reset attempts. Other workloads using the factory retain their own explicit objective.
- Primary/compactor calls and training segments have a 32,768-token combined input/reasoning/output ceiling, including templates, tools, and special tokens. Reserve output as `min(requested_output, 32768 - actual_prompt_tokens)` and compact before no generation room remains. The balanced capacity check is 16,384 input plus 16,384 output tokens; shorter tests are diagnostics.
- Preserve checkpoint/quantization identity, raw behavior probabilities, rewards, masks, optimizer state, and exact resume evidence. Complete-cycle claims require real rollout/reward/update/export/synchronization/fresh-resume evidence and a matched baseline. Component gains do not establish a whole-cycle speedup or learning improvement.
- Use narrow adapters to existing task runners and graders. Never expose reference fixes or verifier internals to an acting model.
- Assigned subagents may inspect source and run bounded CPU checks. The primary agent allocates GPU, Docker, serving, and heavy profiling resources. Do not change live imports, shared services, model weights, or task data without an explicit assignment.
- Retain commands, source revisions, outcomes, failures, and cleanup receipts. Distinguish observations, estimates, and hypotheses. Use bounded individual jobs; no arbitrary campaign-wide cutoff or automatic restart of completed work.
