# Training and profiling contract

Apply the root resource and task-index rules. Consult the local queue and actual receipts for current owners and results; do not treat historical PLAN/STATUS files as dispatch instructions.

## Workload and priority

- Optimize in order: current E2B SFT milestone, Gemma 4 31B QAT SFT, E2B GRPO, then Gemma 4 31B QAT GRPO. Prepare independent later stages concurrently when resources permit.
- The six measured recipes are small/large SFT, vLLM inference, and GRPO. Inference covers both prefill and decode; GRPO covers the complete cycle.
- Preserve the selected model, quantization provenance, LoRA rank, masks, loss, and optimizer contract. The current 32K adaptations use rank 32 and at most 32,768 combined prompt/generation tokens, including templates, tools, and special tokens.
- Record actual useful occupancy. Padding and independent short segments do not establish useful 32K work. Keep official Unsloth notebook baselines, 32K adaptations, and native SWE workloads as separate cohorts.
- GRPO measurements cover generation, rewards, policy evaluation, and real learner updates. Preserve behavior probabilities and the original clipped objective; record zero-variance groups separately from nonzero learner updates.

## Qualification

- Separate implementation repeatability, numerical accuracy, performance, and training quality. Exact hashes are diagnostics; different floating-point outputs or weights alone do not prove an error, and similar losses do not prove correct gradients.
- Start with operation-level semantic/finite checks on retained representative inputs and short performance screens. Stop clearly slower candidates early; reuse unchanged controls.
- For arithmetic/precision/attention/reduction changes, compare native and candidate forward/backward with a higher-precision reference using the same represented BF16 inputs and incoming gradients. Declare justified tolerances before evaluation; inspect distributions and significant outliers.
- Use targeted regressions for launch/caching changes that preserve arithmetic. Reserve matched longer training, held-out quality checks, and multiple seeds for proposed best configurations, milestones, or unresolved uncertainty.
- Before expensive evaluation, record its cost bound, decision, and why cheaper evidence is insufficient. Retain failures and source pins; keep provisional, numerically qualified, and quality-qualified candidates distinct.
- Sustained MFU milestones require a continuous 600-second post-warm-up interval, including communication/waits and all ten one-minute windows. Targets progress through 10%, 15%, 20%, and 25%; report DRAM/PCIe counters and board energy over the same interval. GPU busy percentage and flat graphs do not prove useful MFU or a hardware limit.
- Qualify whole-job time and energy to equivalent quality alongside throughput. In distributed failures, locate the first local divergence from a common checkpoint; reduced-gradient differences do not prove independent failures on every GPU.

Use `research/README.md` to find the user-provided references when a measured bottleneck warrants research. Keep current state and experiment results in local receipts instead of expanding instruction files.
