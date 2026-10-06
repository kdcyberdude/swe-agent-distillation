# Workstation GRPO lab instructions

Read the project-root `AGENTS.md`, `GOAL.md`, `STATUS.md`, and `PLAN.md` before making a lab change. The project-root task index `benchmarks/task_ids.json` is canonical and one-based.

This lab targets the existing `models/gemma-4-31b-it-qat-w4a16-ct` checkpoint, LoRA rank 32, GRPO group size K=6, and the user's 2026-10-01 requirement of **32,768 tokens combined for input, reasoning, and output**. Count templates, tool schemas, and special tokens inside that total. Reserve generation room as `min(requested_output, 32768 - actual_prompt_tokens)` and compact before the prompt leaves no generation room. Training segments have the same combined ceiling. Qualify the balanced 16,384-input plus 16,384-output serving boundary. This user amendment supersedes the earlier 65,536 combined target. An episode may continue across calls through compaction. Preserve the model, quantization provenance, rank, and objective. A shorter test is diagnostic evidence only.

Keep new code and artifacts in this directory. Use thin imports/adapters for existing repository tools. Do not edit the existing runner, model weights, task data, verifiers, active ReSum/QAT campaign, or service units unless the orchestrator explicitly assigns a minimal change. Preserve all uncommitted work.

Discovery agents may read files and run lightweight CPU queries. Only `/root` authorizes GPU loads, Docker experiments, server changes, and heavy profiling after reconciling live jobs and resource leases. Recheck the pre-existing BF16 collector and QAT evaluator before allocating GPUs: both were interrupted by the 2026-09-28 host reboot and were inactive or failed at 15:28 UTC. Do not alter their artifacts or restart them on behalf of this lab. Never expose reference fixes or verifier internals to the acting agent.

Every claim in a deliverable needs a path, command, or captured output. Mark observations, estimates, and hypotheses separately. Record failed attempts. Use bounded tests; no paid services, driver changes, unrelated cleanup, model copies, or broad framework installs.

Subagents own only the files explicitly assigned in their task messages. When a shared file needs changing, report the proposed diff to the orchestrator instead of editing it. The independent evaluator does not edit implementation files.
