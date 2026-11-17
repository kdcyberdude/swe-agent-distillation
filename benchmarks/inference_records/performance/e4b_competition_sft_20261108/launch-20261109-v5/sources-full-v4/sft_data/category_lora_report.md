# Category LoRA SFT pilot

Built 2026-09-29. The 129 tasks indexed by `benchmarks/task_ids.json` remain evaluation only. This pack contains **129 different external source tasks**: 100 training tasks and 29 validation tasks. The numerical coincidence with the 129 evaluation tasks does not indicate overlap. The admission gate rejected no selected episode; a separate issue-text similarity audit found zero of 129 external prompts above 0.6 similarity to any protected prompt (maximum 0.056). Repository and source-task IDs are disjoint between training and validation.

## What is ready to use

The dataset root is `data/sft_category_lora/`. Each of the nine category directories has:

- `train.jsonl` and `validation.jsonl`: one successful source episode per task, with `source`, `axes.family`, `axes.subskill`, and a normalized mini-SWE-agent bash conversation.
- `train_windows.jsonl` and `validation_windows.jsonl`: Gemma 4 chat-template SFT examples. Each row records `loss_start`, `token_count`, and `target_tokens`. Mask every token before `loss_start` to `-100`; supervise only the final assistant tool-call turn.
- `dose_4_train_windows.jsonl`, usually `dose_8_train_windows.jsonl`, and `train_windows.jsonl` for the full dose. The diagnostics and rendering families have fewer than eight training tasks, so only the 4-task and full doses exist there.

The top-level [`catalog.csv`](../../data/sft_category_lora/catalog.csv) identifies every source task, split, category, subskill, teacher, and trajectory. [`experiment_matrix.csv`](../../data/sft_category_lora/experiment_matrix.csv) gives every dose's paths, task and window counts, supervised tokens, and optimizer steps per epoch at effective batch eight. [`build_report.json`](../../data/sft_category_lora/build_report.json), [`window_report.json`](../../data/sft_category_lora/window_report.json), and [`near_duplicate_report.json`](../../data/sft_category_lora/near_duplicate_report.json) provide machine-readable provenance and analysis.

## Coverage and size

Category assignments are a manually narrowed selection from the earlier title-based screen. Subskills distinguish specific behavior within each category. All examples come from pinned [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) Qwen3.6-27B mini-SWE-agent runs, requiring Python, published `resolved=1`, an allowed repository license, and native bash actions. The teacher is above the requested 5B total-parameter cutoff. This controlled pilot does not mix Claude, Gemini, or SWE-agent/OpenHands editor protocols into the Gemma bash format; those candidates remain in `large_teacher_screen.md` until source-specific conversion and quality review.

Of the 129 source episodes, 107 originate from Scale-SWE tasks and 22 from SWE-rebench-V2 tasks. They span 89 source repositories. Per-repository licenses recorded in the trace rows are 63 MIT, 33 BSD-3-Clause, 30 Apache-2.0, and 3 BSD-2-Clause. The native teacher metadata in all 39 scanned Qwen3.6 shards identifies `Qwen3.6-27B`. `catalog.csv` records that teacher's attempts and successes, but every selected task has fewer than four Qwen3.6 attempts. Therefore the saved difficulty label is `few_attempts` for all 129 tasks and **cannot** drive a meaningful hard-task curriculum; use Gemma's external validation outcomes for that.

| Category | Evaluation tasks | Train tasks | Validation tasks | Train windows | Supervised tokens | Median context | P90 context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dependencies and compatibility | 37 | 12 | 5 | 240 | 39,635 | 15,884 | 28,668 |
| Routing and lifecycle | 18 | 15 | 3 | 300 | 70,411 | 14,680 | 30,551 |
| API contracts | 8 | 9 | 2 | 180 | 38,892 | 14,353 | 29,775 |
| Docs and release | 4 | 13 | 5 | 260 | 34,361 | 11,693 | 22,868 |
| Rendering and widgets | 25 | 7 | 3 | 140 | 30,687 | 15,839 | 28,096 |
| Console interaction | 11 | 12 | 3 | 240 | 42,265 | 12,894 | 27,027 |
| Diagnostics and syntax | 12 | 6 | 2 | 120 | 21,375 | 11,776 | 23,976 |
| HTTP semantics | 10 | 13 | 2 | 260 | 54,488 | 15,155 | 29,417 |
| Transport and connections | 4 | 13 | 4 | 260 | 46,019 | 14,045 | 26,721 |
| **Total** | **129** | **100** | **29** | **2,000** | **378,133** | — | — |

There are 580 validation windows with 122,100 supervised tokens. The 2,000 training windows contain **30.40 million full tokens**, of which **1.24%** are supervised assistant tokens. The overall full-window median is **14,323** tokens, P90 **28,833**, maximum **32,256**. Window counts by length are 239 at 0–4k, 250 at 4–8k, 661 at 8–16k, 498 at 16–24k, and 352 at 24–32k. Thus 850/2,000 windows exceed 16k. The window builder dropped older complete action/observation pairs in 122 windows to meet the 32,256-token cap; all intended windows rendered successfully. All 2,000 targets are bash tool-call turns. A 16k-only run would change the data mixture and cannot be compared as if it used the same examples.

The training prompts contain 71 reproduction-style and 29 prose issues, with **zero title-only issues**. The protected evaluation has 39 title-only tasks, so sparse-prompt transfer is an untested gap in this pilot. This should be addressed by finding genuine short source issues or by separately validating any prompt-ablation augmentation before treating it as SFT data.

## First LoRA experiment

Run nine independent adapters from the *same base checkpoint*, one per category. For each adapter, use its category's fixed external validation file for assistant-token NLL and, when source environments are available, task-level pass rate. Sample by source task before choosing one of its windows: the 20 windows from one rollout are correlated observations, not 20 independent tasks.

Use the saved **4-task → 8-task → full-task** dose ladder. At global batch eight, these correspond to 10, 20, and 15–38 optimizer updates per epoch, respectively; exact values and target-token totals are in `experiment_matrix.csv`. Start with one and two passes over each dose, checking external validation after each pass. Continue to four passes only when validation improves. Keep LoRA settings, prompt, harness, decoding, and optimization recipe fixed across categories and doses. The 4-task dose is a pipeline and sensitivity check, not a claim of generalization. The 6-task diagnostics and 7-task rendering full packs are especially small; a null result there would be inconclusive.

Validation has only two to five tasks per family. Token NLL across its 20 windows per task can show optimization progress, but those windows are correlated and do not turn two source tasks into a reliable pass-rate estimate. Expand the external validation pool before making fine-grained curriculum decisions.

Select dose and checkpoint from **external validation**, then evaluate the frozen base and frozen category adapters on the protected 129 with the same harness. Report changed task IDs and paired pass counts by evaluation category. Repeatedly choosing checkpoints from those 129 outcomes would turn the protected set into a development set. No LoRA training or 129-task score improvement has been measured yet, and no number of epochs can be declared sufficient before the external validation curve exists.

Full packs differ in size: routing has 70,411 supervised tokens while diagnostics has 21,375. For a cross-category attribution claim, include a matched-update or matched-supervised-token comparison; otherwise a larger gain may partly reflect more training rather than a better category. Within a category, the nested dose files keep the source-task selection explicit.

## Rebuild and checks

From the repository root:

```sh
uv run --no-project benchmarks/sft_data/build_category_packs.py --output data/sft_category_lora
uv run --no-project --python benchmarks/.venv/bin/python -- python benchmarks/sft_data/build_category_windows.py --root data/sft_category_lora --tokenizer models/gemma-4-31b-it --max-tokens 32256 --windows-per-episode 20
uv run --no-project benchmarks/sft_data/audit_similarity.py --train data/sft_category_lora/all_train.jsonl --validation data/sft_category_lora/all_validation.jsonl --report data/sft_category_lora/near_duplicate_report.json
```

The source-task selection is versioned in [`category_selection.tsv`](category_selection.tsv). It began with 153 reviewed issue titles and repository contexts. Twenty-four selected tasks had no eligible successful trace after the 100k-character and basic format checks; 129 were materialized. Published source resolution labels have not been rerun. The selected tasks have not been audited at code-change level for category purity, and the sample is deliberately too small to establish broad category mastery. The protected-task gate and similarity audit prevent known direct overlap but cannot prove the absence of all semantic overlap.
