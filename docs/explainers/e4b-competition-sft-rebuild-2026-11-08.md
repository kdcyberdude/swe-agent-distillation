# E4B competition SFT rebuild — November 8, 2026

The [competition contract](../../benchmarks/sft_data/competition_contract.md)
defines supported controls and the replacement data recipe. The published host
uses a 32,768 combined context and native compaction at 14,336, with interval 15,
overlap 2 and retention 5. Our preferred local 75% trigger is an experimental host
setting, outside the inspected submission interface.

## Restored source corpus

All **2,700 selected source traces** were rehydrated from the original fifteen
hash-verified Parquet shards: **2,400 training / 300 validation**, with the original
repository split and selection preserved. No restoration/admission rejection
occurred. This is the source corpus, not a claim that all 2,700 will pass native
replay. The old active corpus excluded fifteen episodes during replay; the new
replay must make its own explicit complete/quarantined decisions.

Training contains 85,880 assistant decisions, 83,480 intermediate observations,
35,650 separate published reasoning spans and 64,305 visible pre-action prose
spans. Validation contains 10,253 decisions, 9,953 observations, 4,008 reasoning
spans and 7,680 prose spans. All recorded information in these pre-terminal spans
is accounted for after the documented workspace/channel conversion. There is no
fabricated reasoning for call-only records.

At least one explicit published reasoning field appears in 1,013 training and
125 validation traces (1,138 total). All 2,700 traces contain some visible
pre-action explanation. Across both splits, 86,379 decisions have reasoning or
pre-action prose and 9,754 have neither; missing thoughts are not invented.

The independent audit reread the immutable source records and checked raw-message
hashes, all action counts, rationale text, per-span source/mapped hashes and
offsets, and every intermediate observation. It found **zero missing/changed
admissible spans or observations**. Post-submission source output/narration is
retained in the original shard and recorded by tail hash/count; it is excluded
from the already-terminal native continuation.

There are 713 training repositories and 73 external validation repositories, with
no overlap. All 129 canonical evaluation tasks and their whole repositories stay
excluded. The additional TF-IDF issue-similarity screen found zero cases above
the 0.6 review threshold (maximum 0.06949). This lexical screen does not prove
absence of paraphrases. All ten broad families and five teacher groups remain
represented; this does not certify complete repository/API/difficulty coverage.

## Corrected training representation

Published explicit reasoning and visible pre-action prose render before the call
using Gemma's real thought channel. Span provenance distinguishes their original
fields and visibility. Ordinary `content` could place that prose after the call
and tool result in this tokenizer, so it is empty on converted action targets.
The generation prefix's already-open thought channel is continued directly.

Each completed replay will supervise every eligible action once, plus separate
E4B summary decisions. Earlier assistant history and all tool results are masked
conditioning. No tool command executes during conversion or replay. The native
compactor's text-only input is reproduced; structured tool payloads are not added
to its prompt. E4B summary reasoning and final text are retained in the actual
ADK compacted Content. Gemma's native template can omit older thoughts from an
actor prompt, so retention in session state does not guarantee rendering every
older thought on every request.

The recipe retains the public compiler's 16,384 output ceiling and raises thinking
from 4,096 to 16,384, with `include_thoughts:true`. Thinking shares output capacity
with the eventual call/answer. The training-source thought inventory totals
16,640,217 tokens after conversion: median 37, 95th percentile 810, 99th 2,806,
maximum 28,904. There are 430 thoughts above 4K and seven above 16K. Validation has
1,724,355 such tokens and maximum 15,713. Oversized targets/contexts are rejected
explicitly, never clipped. The same recipe is wired into the declarative profile.

Request ceilings also need serving qualification: older vLLM validation can
reserve the full requested output allowance, while newer local code can clamp
generation to remaining context. A schema-valid 32K output request therefore
cannot be assumed to work on the unpublished scoring host. The queued serving
screen remains necessary before admitting a full replacement training dataset.

## Verification and queued work

The native CPU dataset suite passes 56 tests using the real E4B tokenizer and
organizer ADK. Eight trainer CPU tests pass, including mask/gradient weighting,
the v5 loader and TensorBoard events. A task-free actual-compiler probe accepts
the profile and confirms 16K thinking/output, retained thoughts and persistent
task interpolation. It executes no model or tool call. The installed compactor,
config and compiler/generation source bytes match the freshly downloaded official
wheels (ADK 1.36.1, adk_submission 0.2.13, swegemma 0.2.11, adk_eval_core 0.1.0).

At the user's request, image generation keeps the GPU. A quiet local queue waits
for the single 5090 to have no compute owner, then uses the shared lab/per-UUID
lease. It does not stop, pause, disable or unload any image service. The first
job is a 20-trace E4B summary qualification, bounded to two active hours and a
48-hour admission wait. It releases the GPU after that screen. Review the actual
summaries and serving behavior before launching full replay and fresh SGD.

**Fresh E4B summaries, final tokenized-window counts, model-quality evaluation
and replacement training remain pending.** Old checkpoints/corpora remain
available; an old optimizer state must not be resumed against the changed labels.

The next user-directed run is `e4b-reasoning-v5-2ep-20261108-r1`: **two epochs**,
fresh LoRA/optimizer state, the new `replay-v5-full` dataset after admission, and
separate checkpoint and TensorBoard directories. This supersedes the older
three-epoch setting for this replacement run. The saved configuration is
`/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/next-training-run.json`;
its source snapshot and input-admission path are pinned there. Checkpoints remain
mandatory at each epoch boundary. The comparison view at
<http://127.0.0.1:6007/> preserves the previous run as `previous-run`; the new
run appears after its first real training event. The original port 6006 view and
all prior event files remain intact. This preparation does not start training or
alter the queued summary job's GPU admission policy.

The corrected source preview is live at <http://127.0.0.1:8767/> under
`e4b-restored-source-viewer-20261108-v2.service`, with a preserved source snapshot,
one CPU core, 2 GiB RAM and no GPU. It shows every source decision, original task,
reasoning/prose provenance, converted calls and historical results. Its labels
explicitly distinguish source decisions from final training windows. The older
token/mask viewer stays on port 8766. Six CPU viewer regressions pass; a real
headless Chrome check passes search, both reasoning categories and next-decision
navigation without browser exceptions. Verification and reasoning coverage are
saved under `source-viewer-v2/`.

## Reproduction and receipts

Artifacts: `/alex/gemma_swe_artifacts/e4b_competition_sft_20261108/`.

- `corpus-v1/report.json`: selected sources, hashes, counts and repository splits.
- `preservation-audit-v1.json`: independent all-source span/observation checks.
- `length-inventory.json`: thought-token percentiles and oversized decisions.
- `near-duplicate-report-v1.json`: protected issue similarity screen.
- `cpu-tests-v5.log`, `trainer-cpu-tests-v1.log`, `profile-compiler-probe.json` and
  `runtime-identity.json`: CPU and source-identity evidence.
- `queued-screen-v3.json`, `queue-status-v3.json`, `sources-screen-v3/`: pinned
  queued job and sources. Earlier prepared queue versions are preserved as
  superseded before admission.

Use `rebuild_competition_corpus.py` with `--selected` pointing to the original
`corpus-task-anchor-v1`, the expanded source manifest and immutable downloads.
Use a new `--output` directory. Then run `replay_adk_compaction.py` inside the
source-matched organizer environment with the E4B server, generic official tool
fixture and the rebuilt corpus. Preserve every complete/quarantined receipt.
