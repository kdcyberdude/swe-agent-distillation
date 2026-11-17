# E4B dataset build and two-epoch training

The November 9 pipeline generates E4B compactions for the restored 2,700 external
traces, checks the resulting examples, then starts a fresh rank-32 LoRA for two
epochs. The new run is `e4b-reasoning-v5-2ep-20261108-r1`. Its initialization uses
the original E4B QAT weights and a new optimizer.

The completed screen generated 34 summaries for 20 traces. One trace was excluded
because a summary explicitly cleared unresolved work while its handoff still
described a pending test. All 599 examples retained from the other 19 traces passed
exact template/token, mask, source-action, original-task, summary-continuation,
context and holdout checks. Final full-dataset counts will be written after replay.

## What runs automatically

1. Four replay processes keep up to 32 E4B summary requests in flight. Historical
   task commands never execute. The original replay, failed attempts and summaries
   remain preserved.
2. Whole episodes with contradictory summary completion claims are excluded.
   Every retained example is checked again against the exact Gemma tokenizer and
   its source. Independent replay shards are checked concurrently on CPU, followed
   by a global split, duplicate, coverage and input-hash check.
3. Training starts only after `training-admission.json` passes. The GPU lease and
   existing compute/image owners are checked again. Image services stay untouched.
4. The trainer uses the qualified native sparse MLP implementation, effective
   batch 4, microbatch 1, rank/alpha 32, AdamW8bit and learning rate `2e-5`.
   It saves every 500 optimizer updates and at every epoch boundary. Full external
   validation runs before training and after each epoch; a fixed panel runs every
   500 updates. The safety timeout is fourteen days; this is not a runtime estimate.

The context limit remains 32,768 combined input/output tokens. The supported
submitted output cap is 8,192, with a 16,384 thinking budget sharing that output
space. The public compiler restores its 16K default when an output cap is omitted
or null. A real API probe rejected a 20.7K input with that default; the 8K cap
accepted a 20.8K input. Oversized inputs or targets are excluded without clipping.
Native ADK compaction settings and the student summary prompt remain unchanged.
Offline summary guidance and the contradiction filter improve target quality;
they do not certify every summary fact or establish task-solving accuracy.

## Start and resume

The pipeline already schedules the first start after dataset qualification.
For a manual fresh start, after the GPU and dataset are ready:

```sh
/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/train start
```

To resume this run from its latest complete checkpoint:

```sh
/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/train resume
```

An explicit checkpoint directory may follow `resume`. Resume restores the adapter,
optimizer, RNG state and training position. It keeps the same new TensorBoard run
and writes into a separate attempt directory. It checks checkpoint integrity and
refuses mismatched training source, dataset or recipe. A fresh start refuses to
overwrite an existing training output. Both commands use `uv`, the required local
dependencies, a UUID lease and the same resource limits as the automatic start.

The exact underlying command and environment are recorded at launch in
`/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/command-e4b-reasoning-v5-2ep-20261108-r1.sh`
and the corresponding `launch-*.json`. Resume attempts have their own receipts.

## Logs and examples

- Current pipeline state:
  `/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/pipeline-v5-status.json`.
- Dataset and admission manifest:
  `/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/replay-v5-full/`.
- Checkpoints:
  `/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/runs/e4b-reasoning-v5-2ep-20261108-r1/`.
- [TensorBoard comparison](http://127.0.0.1:6007/): the previous run remains visible;
  the new run appears after its first real event.
- [Final decoded examples](http://127.0.0.1:8768/): starts after final admission.
  It shows the exact token IDs and loss masks used by this run.
- [Restored source preview](http://127.0.0.1:8767/): available during generation.

All 129 canonical tasks and their repositories remain protected from SFT. The
external validation split uses separate repositories. Previous datasets,
checkpoints and TensorBoard events remain intact.
