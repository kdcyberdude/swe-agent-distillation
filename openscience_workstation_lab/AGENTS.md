# OpenScience and quantization experiments

Apply the root instructions. This directory preserves optional local integration experiments; historical adapters, configs, reports, and STATUS records are not a supported standalone CLI in a fresh clone. Read the specific retained source and receipt only when assigned to continue that experiment.

## Durable study contract

- Compare OpenScience with existing harness rows on the original first 24 tasks in `benchmarks/focused_tasks.json`, using the same verifier/reset semantics and declared generation/episode limits. Preserve the frozen 48-task winner and results.
- Quantization comparisons use the existing Agentic-27B checkpoint and the same mini-SWE-agent harness. Record the actual weight representation, source/calibration, hardware/backend support, context, and sampler settings; do not silently substitute a model.
- Repeated-attempt cohorts come from actual saved baseline failures, with predeclared seeds and complete attempt costs. Report per-task outcomes and uncertainty; incomplete attempts do not establish pass-at-k.
- Reuse task runners, graders, manifests, and checkpoints through narrow adapters. Never expose reference fixes or verifier internals to an acting model.
- Subagents own only assigned files and bounded CPU work. The primary agent coordinates GPU, Docker, serving, heavy profiling, installs affecting the active environment, and shared leases. GPU6 and unrelated services remain excluded.
- Preserve local results and pinned sources. Record actual commands, model/checkpoint provenance, reset/grader identity, outcomes, timeouts, resource use, and cleanup. Keep observations separate from estimates and proposed configurations.
