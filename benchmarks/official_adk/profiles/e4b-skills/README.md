# Measured E4B workflow and experimental skills

The November 8 reasoning-preserving SFT recipe uses `competition-context/` with
a 16,384 thinking budget sharing the submitted 8,192 output ceiling. It follows the
[competition data contract](../../../sft_data/competition_contract.md). This new
generation setting awaits serving/task qualification; historical frozen controls
and their measured accuracy retain their original settings.

`validated-workflow/` is the strongest fully measured candidate in the 2026-11-06 local comparison. It uses native ADK file tools and a focused repair prompt. Its two fresh optimization-holdout runs solve 2/37 qualified tasks each, versus 1/37 each for the original submission. This meets the predeclared paired rule; the small sample does not establish private competition accuracy.

The [full report](../../../../docs/optimize/e4b-category-skills-report.md) includes all 129 tasks across the frozen 84-development / 45-held-out partitions, raw scores, control qualification, regressions, speed and power. Source hashes and the evaluated archive hash are in `release.json`.

The source folder is byte-identical to the frozen candidate. The unchanged, actually evaluated [submission ZIP](../../../inference_records/final-candidate-holdout-b/gemma-4-e4b-it-qat-w4a16-ct/submission.zip) is retained with the benchmark records.

To replay the complete 129-task cohort from this managed checkout, choose a new output directory:

```sh
/home/kd/.local/bin/uv --cache-dir /tmp/gemma-harness-read-cache run --no-project \
  --python /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python python \
  benchmarks/official_adk/single_gpu.py \
  --repository-root /home/kd/Desktop/proj/gemma_swe \
  --records-root /home/kd/Desktop/proj/gemma_swe/benchmarks/inference_records \
  --output /alex/gemma_swe_artifacts/e4b_workflow_replay_NEW \
  --gpu-uuid GPU-1738707b-dfa6-96df-839a-a291d4272011 --models e4b \
  --task-minutes 180 \
  --competition-settings \
  --submission-dir benchmarks/official_adk/profiles/e4b-skills/validated-workflow \
  --image sha256:825ec35eb69b3c93537c481698ffaaef33443a4450b6a5a0e9a0be1ddda93cf9
```

The runner checks shared lab ownership and takes its normal exclusive UUID lease. It allows up to 48 active actors, seq128/scheduler8192, 32,768 combined input/reasoning/output context, an 8K generation allowance including 4K thinking, 180 agent minutes, 100 tools and 500 turns. The official host compactor, registered tool implementations and verifier are unchanged. It uses the original weights with no adapters or fine-tuning.

`experimental-refined-skills/` is the complete tested submission containing the five native skills and first-call routing. It resolves 6/61 qualified development tasks in both samples and does not beat the workflow. Its loading succeeds for 77/84 and 76/84 actors. It is preserved for further experiments, not recommended as an accuracy improvement.

The parent `skills/`, `system.md` and `tools.json` remain the seed used by `skill_accuracy.py prepare --variant skills`. These seed assets differ from the validated workflow. All candidate attempts, including the interrupted sixth repeat, remain in the inference records.

`competition-context/` uses the current SFT prompt/tools with an8K output cap. Replay rejects inputs or targets that exceed the submitted allowance without truncation. This is a recipe choice, not a competition-required reservation. `dynamic-context/` requests up to32K and requires `single_gpu.py --no-competition-settings`; the local host tokenizes each request and clamps output to the remaining shared context. The runner uses the public14,336 compaction trigger with `--competition-settings` and the local24,576 trigger otherwise. Both profiles are experimental, not accuracy-qualified replacements.

Both current context prompts retain the original task through native ADK session-state interpolation: `{problem_description}` and optional `{hints?}` are rendered into the instruction on every coding request. The organizer already populates that state. This keeps the task alongside native summaries and recent events after compaction without a custom host callback. The frozen workflow remains the historical control. Summaries remain lossy; native ADK omits older tool payloads from its summarizer input.

The two current context profiles and new single-GPU campaigns allow200 tool calls and180minutes/task, matching the public host's tool-call default and the requested time budget. Historical pinned campaigns retain their100-call settings. Both new baseline and LoRA evaluations must use the same updated limits.

For a trained submission, add a standard PEFT adapter and declare it on the root agent. The official compactor uses that agent's canonical model, including the adapter, so solving and summarization share the same trained E4B. The finite runner/readout separates available adapters from those used by completed provider calls; LoRA runs report base-model matrix work separately because the FLOP estimator does not count added LoRA operations.
