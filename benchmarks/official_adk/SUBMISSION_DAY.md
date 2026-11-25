# Submission day checklist: `gemma-4-developer-agent`

**The owner presses submit.** No script or agent in this repository submits. Each Kaggle run uses one of the
day's slots (1 per day, 1 pending at a time). Turnaround is 20–40 h. The final deadline is **2026-12-02 23:59 UTC**.
Whether a submission still pending at the deadline counts was never answered, so upload by **2026-11-30 ~12:00 UTC**.

Run everything from the repository root. Set `PY=/alex/gemma_swe_artifacts/kaggle_submission_20261126/cpu-env/bin/python`.
To rebuild that environment, see "Submission packager" in [README.md](README.md). Write outputs to a new
`OUT=/alex/gemma_swe_artifacts/kaggle_submission_$(date +%Y%m%d)/final-1`.

## 1. Choose the inputs (owner decision)

- **Adapter:** a PEFT dir with `adapter_config.json` and `adapter_model.safetensors`, for example
  `/alex/gemma_swe_artifacts/opd/<run>/checkpoints/latest/adapter` or `/alex/gemma_swe_artifacts/opd/<run>/adapters/vNNNNNN`.
  Choose it from paired local evaluations. Check the no-patch and cap-hit rates, not only the solve count
  ([insights](kaggle_insights.md) §5).
- **Submission dir:** `benchmarks/official_adk/profiles/opd-e4b`. It matches the OPD training harness: `pi` prompt
  and tools, temperature 1, top-p 1, thinking off, 8,192 output tokens, `adapter: opd`, and a 4-minute task cap.
  To change it, edit a copy and re-run steps 2–4.

## 2. Pack (refuses on any FAIL)

```sh
$PY benchmarks/official_adk/pack_submission.py pack benchmarks/official_adk/profiles/opd-e4b \
  --adapter /alex/gemma_swe_artifacts/opd/RUN/checkpoints/latest/adapter:opd \
  --base-model /alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct \
  --training-config /alex/gemma_swe_artifacts/opd/RUN/config.json \
  --output $OUT
```

Expect `PACKED … NOT submitted.` and no FAIL lines. Read every WARN.

## 3. Verify the exact bytes you will upload

```sh
$PY benchmarks/official_adk/pack_submission.py verify $OUT/submission.zip \
  --base-model /alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct
(cd $OUT && sha256sum -c SHA256SUMS)
```

## 4. Dry run through the official evaluator (CPU, under a minute)

```sh
$PY benchmarks/official_adk/pack_submission.py dry-run $OUT/submission.zip \
  --tasks httpx_3672 requests_6592 --output $OUT-dryrun
```

All seven `dry_run.*` checks must PASS, including `compaction_ran`, and `served model ids requested` must be
`['opd']`. That covers solving calls and host compaction summaries.

## 5. Optional: real vLLM 0.19.1 LoRA load (needs a free GPU)

Only after `benchmarks/training_perf/gpu_queue.py status` shows a free, allowed card. Never use GPU6, and never
use a card that OPD, `inkling-actors-*`, `e4b-eval-*` or `opd-*` holds. Build the scorer image from
`prepare.py --local`'s Dockerfile (`vllm/vllm-openai:v0.19.1` plus the organizer wheelhouse). Start it with the
command preflight prints as `scorer.vllm_command`, using `--tensor-parallel-size 1`. Confirm that `/v1/models`
lists `opd` and that one chat request with `"model": "opd"` returns. This step has not been run here: both
visible GPUs were busy.

## 6. Owner: upload

```sh
kaggle competitions submissions gemma-4-developer-agent   # must show nothing pending
kaggle competitions submit gemma-4-developer-agent -f $OUT/submission.zip -m "E4B+OPD opd-e4b <sha256 first 12>"
```

The web "Submit Prediction" upload of the same `submission.zip` works too. Record the time, the message and the
archive sha256 in `$OUT/manifest.json` (`submitted`), and keep `$OUT`.

## 7. After scoring

- Error, or "Notebook Timeout": the cause is almost always budget (12 h) or packaging. Compare against
  [insights](kaggle_insights.md) §3–4 before using another slot.
- Select up to **two final submissions** on the Kaggle Submissions page before the deadline. For the
  small-model prize, at least one must be E4B/E2B.
