# E4B packed training command

Prepared on November 9, 2026. **Training was not launched.** The GPU is busy and the user will launch it later.

Use the learned LoRA weights from the latest complete checkpoint, with a fresh optimizer and schedule on the packed dataset. Packing removes repeated context computation while retaining the same supervised targets. It does not make the earlier weights obsolete. The unchanged 64-window external validation panel improved from NLL 0.806803 at step500 to 0.762385 at step1000; this is teacher-forced validation, not task accuracy.

The latest complete, integrity-checked checkpoint at preparation time was:

```text
/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/runs/e4b-reasoning-v5-2ep-20261108-r1/step-001000
```

It contains 1,000 updates and 4,000 completed training windows. Unsaved updates after that checkpoint cannot be recovered. The launcher selects the highest complete old checkpoint again when invoked, checking all recorded file hashes.

Run this when the GPU is free:

```sh
/alex/gemma_swe_artifacts/e4b_packed_sft_20261109/train start
```

This starts a separate packed run, retains the old run, and creates a new TensorBoard log. It does **two additional packed epochs**: 342,871,446 training input tokens, plus validation and qualification. The existing checkpoint adds approximately 4.8% of an epoch of prior exposure. It is a warm start, not an exact continuation of the old optimizer. The old unpacked `train resume` command does not consume the packed dataset.

The new recipe keeps the published E4B compressed-tensors INT4 base, rank32/alpha32, assistant-only loss, LR2e-5, AdamW8bit, weight decay0.001, five warm-up updates and linear decay. Each update consumes one actual pack of at most32,768 tokens. Independent sequences have reset positions and isolated causal attention; related decisions share their unchanged earlier context. The dataset has5,239 training packs per epoch. Different minibatches and a fresh schedule can change learning dynamics; identical targets do not imply identical training trajectories.

Before the first update, the worker compares original-prefix and packed losses and every adapter gradient at the loaded checkpoint, checks task/future-token isolation, and performs backward on the largest token/target packs. The predeclared tolerances are absolute NLL0.01, relative gradient L2 at most0.05, gradient cosine at least0.999 and exactly zero causal-isolation loss change. Qualification has a one-hour bound. It stops on a failure instead of silently training without isolation. Torch's built-in FlexAttention is requested; its production E4B/Unsloth GPU compatibility and speed remain untested. There is no measured packed speedup or MFU claim yet.

Checkpoints are saved every128 updates and at each epoch end, before epoch validation, with optimizer/RNG/data/source integrity metadata. A graceful interruption also saves a checkpoint. To resume an interrupted **new packed run**, use:

```sh
/alex/gemma_swe_artifacts/e4b_packed_sft_20261109/train resume
```

This loads the most recently written complete packed checkpoint and its optimizer/RNG/counters. A separate attempt directory retains its failures and receipts; it continues the same packed TensorBoard log. It refuses changed source/data/recipe hashes.

The launcher refuses an owned GPU or active lab workload, then takes the shared lab and exclusive UUID lease. It requests only GPU `GPU-1738707b-dfa6-96df-839a-a291d4272011`, currently legacy launch index5, with CPU quota8 cores and RAM128GiB. Shared launcher source hashes are checked to protect that mapping. Local queue status is recorded at admission/completion. The14-day worker wall limit is a safety bound, not an ETA; the lease wrapper allows two additional hours for startup/shutdown. No GPU work or availability monitoring was started during preparation.

When launched, TensorBoard is served at `http://127.0.0.1:6008/` if that port is free, with the previous and new logs available together. The new run writes training loss, gradient norm, learning rate, epoch and actual token throughput. The fixed64-window panel and full packed validation use separate tags. The panel also reports task-mean, family, action/summary and compaction-depth NLL. Initial and epoch-end full validation cover all external validation targets. Saved checkpoint quality still requires validation and eventual executed-task evaluation.

Pinned configuration and sources:

```text
/alex/gemma_swe_artifacts/e4b_packed_sft_20261109/training-command-v1/config.json
/alex/gemma_swe_artifacts/e4b_packed_sft_20261109/training-command-v1/source/
/alex/gemma_swe_artifacts/e4b_packed_sft_20261109/training-command-v1/runs/
```

CPU verification passed20 checks across the packed dataset, new launcher/input builder, and existing trainer regression suites. The real tiny Gemma shared-KV CPU test checks losses, gradients and context isolation. Both pinned command help paths passed with CUDA hidden. These checks do not replace the deferred GPU qualification.
