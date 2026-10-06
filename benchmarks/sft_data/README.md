# External SFT seed for the 129-task evaluation

All 129 IDs in [`task_ids.json`](../task_ids.json) are **evaluation only** for this effort. The existing `resum_task_splits.json` assigns some of those IDs to training and validation for a separate experiment; do not use its tasks, rollouts, patches, or summaries in this SFT run. The protected index is one-based: #21 is `fastapi_5077`.

The [100-dataset inventory](../training_dataset_inventory.md) checks every supplied CSV entry at the dataset-card/API level and groups overlapping releases. The [evaluation taxonomy](../eval_129_taxonomy.md) reduces the 129 tasks to nine repair skill families. It uses reference metadata only for aggregate coverage planning; no evaluation solution content enters the SFT data.

The [mini-SWE-agent source census](mini_swe_census.md) is a first-pass filter of the 100 candidates by agent scaffold. It counts distinct task IDs, successful task IDs where labels exist, and cross-source SWE-smith overlap before any broader dataset expansion.

The [category and difficulty screen](mini_category_difficulty_report.md) narrows successful Python source tasks to 2,410 provisional issue-title matches across the nine evaluation families. It also records the trace-generating models and published teacher-success frequencies. The screen is a candidate inventory, not an admitted SFT set.

The [larger-teacher screen](large_teacher_screen.md) adds successful Claude, GPT, Qwen3.5-122B, MiniMax M2.5, and multi-model Verified candidates. It excludes known teachers below 5B total parameters and brings the deduplicated focused inventory to 2,640 provisional source tasks. Proprietary model sizes are undisclosed and kept as a separate flagged tier.

The [category LoRA pilot](category_lora_report.md) is a directly usable, narrower nine-pack SFT dataset: 100 external training tasks, 29 repository-disjoint validation tasks, and 2,000 Gemma-rendered training windows. Its task catalog, dose matrix, context analysis, and rebuild commands are in that report.

## Current concrete seed

`build_seed.py` reads four pinned Parquet shards from [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces), specifically `minisweagent/qwen36_27b/swe-rebench-v2` at revision `f8fb5b3d2c787f85f8a00f5fe04fe3f1a11088ef`. The dataset card reports CC-BY-4.0; the builder also requires an explicit per-repository MIT, Apache-2.0, BSD-2-Clause, or BSD-3-Clause license. It admits published `resolved=1` Python traces with native `bash` calls, caps conversation length, quarantines all four evaluation repositories, then runs the 129-task holdout guard. The published resolution label has **not** been independently rerun locally.

The seed was deliberately kept small and split by whole repository. The current pinned build has **585 episodes from 237 repositories: 541 training episodes across 214 repositories and 44 validation episodes across 23 other repositories**. The nine family counts plus a general-repair control are recorded in `data/sft_seed/report.json`. Family labels come from transparent issue-text keyword rules; they are sampling hints, not a claim that every example teaches the assigned subsystem. The underfilled targets, especially API contracts and console interaction, are recorded in that report. Add targeted external rollouts for those areas before expanding to broad code corpora.

The saved training epoch has **2,705 assistant-turn windows** and validation has **220**. Every window was rendered through the local Gemma 4 tokenizer and fits at most 32,256 tokens. The target is the final assistant message; `loss_start` marks its first token. The earlier system, issue, assistant history, and tool observations are conditioning only. Some windows drop old complete assistant/tool pairs to fit context; the number dropped is stored per row. Teacher reasoning fields and reference gold patches are not copied into the SFT rows. The original source prompt and target `bash` calls remain intact.

The large JSONL files live under the ignored `data/sft_seed/` directory. Their SHA-256 hashes, source revisions, family counts, token counts, and loss-mask checks are in its reports. Rebuild them with:

```sh
uv run --no-project benchmarks/sft_data/build_seed.py --output data/sft_seed
uv run --no-project benchmarks/sft_data/audit_similarity.py \
  --train data/sft_seed/train.jsonl --validation data/sft_seed/validation.jsonl \
  --report data/sft_seed/near_duplicate_report.json
python benchmarks/sft_data/sample_epoch.py \
  --train data/sft_seed/train.jsonl --validation data/sft_seed/validation.jsonl \
  --output data/sft_seed/epoch_000.jsonl --report data/sft_seed/epoch_000_report.json
benchmarks/.venv/bin/python benchmarks/sft_data/prepare_windows.py \
  --input data/sft_seed/epoch_000.jsonl --output data/sft_seed/epoch_000_windows.jsonl \
  --report data/sft_seed/epoch_000_windows_report.json
benchmarks/.venv/bin/python benchmarks/sft_data/prepare_windows.py \
  --input data/sft_seed/validation.jsonl --output data/sft_seed/validation_windows.jsonl \
  --report data/sft_seed/validation_windows_report.json
```

The lexical near-duplicate audit found **0 of 585** issues above a 0.6 word n-gram TF-IDF cosine threshold against the 129 protected statements (maximum 0.054). This is an extra screen; paraphrases and copied code fragments can evade it. The admission guard also checks IDs, repository aliases, issue/PR numbers, commits, exact issue/title/patch matches, and verbatim protected prompts. Keep manual provenance review before adding another source family.

## Adaptive training cycle

1. Train the BF16 Gemma adapter using `epoch_000_windows.jsonl`. Tokenize with the same local Gemma tokenizer/template recorded in the window report. For each row, set label IDs before `loss_start` to `-100`; supervise only the final assistant turn, including its tool call. Do not treat `messages` as a standard all-assistant-turn loss example. The existing `resum_training.py` is a segmented GRPO trainer, **not** an SFT trainer; no SFT optimizer step or model improvement has been run here.
2. Hold the 44 external validation tasks out of every optimizer step. Measure teacher-forced assistant-token NLL on `validation_windows.jsonl` for an early-stopping trend. For stronger evidence, run the trained policy in those source task environments and record distinct task-level `attempts` and `passes` by family. At three to eight validation tasks per family, a single pass-rate change is noisy; the sampler shrinks weak-family adjustments toward the base mixture.
3. Supply optional external validation feedback to `sample_epoch.py` for the next epoch. The metrics file must contain the current validation file's SHA-256, so it cannot silently target a different pool:

   ```json
   {"validation_sha256":"<hash from validation_windows_report.json:input_sha256>",
    "families":{"dependency_compatibility":{"attempts":4,"passes":1}}}
   ```

   The sampler begins with the nine-family proportions from the evaluation taxonomy plus 5% general repair. It upweights weak families using a smoothed pass estimate, normalizes the mixture, and caps each source task at three exposures per epoch. It reports weights and repeated draws. The optional feedback is **not** a result on the 129 evaluation tasks; do not feed those tasks to this loop.
4. Freeze the chosen checkpoint, prompt, harness, decoding settings, and sampling policy before a 129-task evaluation. Repeated model selection against those same 129 outcomes would make them a development set despite zero gradient exposure. Record strict grader results and the five tasks with known calibration exclusions separately when reporting any score.

The 129-task target is an aspiration. A small, verified SFT seed can improve the agent's repair behavior, but it cannot establish or guarantee a 100% pass rate. The next evidence is an actual BF16 SFT step, source-task validation, then a frozen evaluation on all 129.
