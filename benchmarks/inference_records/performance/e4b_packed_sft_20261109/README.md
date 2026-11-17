# Packed E4B agentic SFT dataset

The complete dataset is at
`/alex/gemma_swe_artifacts/e4b_packed_sft_20261109/dataset-v1`.
Its manifest is `cpu_verified`. Every one of the 92,806 original train and
validation windows was checked against the reopened packed bytes. Production
E4B QAT GPU execution and training quality remain unqualified; the running
suffix-only job has not been changed.

## What changed

The builder combines the longest consecutive actions whose complete native token
sequences are exact prefix extensions. All original assistant target spans remain
supervised exactly once. It starts a new sequence when context changes, including
compaction boundaries. Summary-generation examples remain separate.

Best-fit decreasing then places these sequences into batches of at most 32,768
tokens without splitting, clipping, or dropping any sequence. Each sequence has
its own position IDs starting at zero and its own cumulative-length boundaries.
The attention backend must enforce causal attention independently within each
sequence, for both sliding and full attention. Gemma shared KV must preserve these
boundaries. A dense causal mask over the whole concatenated batch would be wrong.

Reasoning, native tool-call syntax, tool observations, original tasks, summaries,
and continuation contexts are retained as token IDs. Assistant reasoning, actions
and summaries receive their original loss labels. Tool observations and other
conditioning spans remain masked. The existing summaries are reused; no model
inference or changes to the competition compactor were required.

## Exact counts

- Training: 2,280 traces and 82,738 original targets become 18,612 independent
  multi-turn sequences in 5,239 packed batches. Processed tokens fall from
  721,938,625 to **171,435,723 per epoch**, a **76.25% reduction**. All 29,118,667
  supervised tokens remain.
- Training occupancy: **99.8626%** of fixed 32K capacity. Even a consumer that pads
  every batch to 32K would process 171,671,552 tokens per epoch. A variable-length,
  padding-free consumer processes the actual 171,435,723 tokens.
- The token-count lower bound is 5,232 batches; the actual layout uses seven more.
  This is a packing-efficiency comparison, not a proof of globally optimal packing.
- Two training epochs: **342,871,446 actual tokens**, compared with 1,443,877,250
  in the original representation. Supervised targets total 58,237,334 either way.
- Validation: all 289 traces and 10,068 original targets become 2,241 sequences
  in 623 packed batches, with **20,338,358 tokens per full pass** and 99.6272%
  fixed-capacity occupancy. All 3,306,601 validation target tokens remain.
- Two training epochs plus three full validation passes: **403,886,520 tokens**,
  excluding periodic panels and any qualification runs.

These counts measure processed sequence tokens. They do not establish a 4.21x
wall-time speedup, hardware-limit claim, or improved coding-task accuracy.
Packing several independent sequences into 32K is not evidence of a single
useful 32K conversation.

## Storage and reader

Each split contains `tokens.u32` (little-endian uint32 tokens), `segments.jsonl`
(offsets, original source references and supervised spans), and `packs.jsonl`
(whole-sequence assignments and batch totals). The reader loads only the requested
batch rather than materializing hundreds of millions of Python integer objects.

`benchmarks/sft_data/packed_compaction.py` contains the builder and reader.
`PackedDataset.torch_inputs()` emits labels with multiple supervised spans,
reset position IDs, int32 `cu_seq_lens_q`/`cu_seq_lens_k`, and maximum sequence
lengths. It omits a 2D attention mask so that an all-ones mask cannot accidentally
override the variable-length sequence boundaries.

The old trainer's `loss_start` schema cannot represent these masks. Do not point
that worker at the packed directory. A new consumer must use the packed reader
and qualify its actual Unsloth/attention path before updating weights. Optimizer
batch accounting must use original decisions or supervised tokens explicitly;
four packed batches contain more decisions than the old batch of four examples.
The current checkpoint and optimizer state require an explicit migration or a
new run identity, rather than bypassing source/data/recipe checks.

## Verification

Eight new CPU regressions cover exact-prefix grouping, compaction breaks, masked
tool gaps, full source/output integrity, split isolation, packing coverage and
position resets. A causal FP64 fixture matches the original masked loss and all
parameter gradients within 1e-12 tolerances. A tiny native Gemma 4 fixture with
shared KV, per-layer inputs, double-wide MLP and sliding/full attention matches
loss and every parameter gradient within declared FP32 tolerances. Perturbing one
packed sequence leaves the next sequence's outputs unchanged.

The full corpus was independently reopened and verified after building. Source
admission hashes, every original prefix and target span, output file hashes, and
all segment assignments passed. This reuses the admitted corpus's protected-task
exclusions and repository-disjoint split; no new traces were admitted.

The production original-CT E4B model, patched GPU attention, 32K capacity, sustained
throughput and held-out training-quality comparison still need qualification.
The tiny native CPU test is not that qualification.

## Reproduce

Run from the repository root with the benchmark interpreter:

```sh
UV_CACHE_DIR=/tmp/e4b-audit-uv-cache uv run --offline --no-project \
  --python /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python python \
  benchmarks/sft_data/packed_compaction.py build \
  --source /alex/gemma_swe_artifacts/e4b_competition_sft_20261108/replay-v5-full \
  --output /alex/gemma_swe_artifacts/NEW_PACKED_DATASET
```

Use `verify` with the existing output to repeat the independent verification.
Build refuses to overwrite an existing directory. The original completed build
uses its retained source snapshot under `e4b_packed_sft_20261109/source`; a subsequent
reader/packing cleanup was separately checked to produce identical assignments
for all real train and validation sequences. The original source pin is retained.

The implementation follows the variable-length sequence-isolation and best-fit
packing approach described in the primary
[TRL packing documentation](https://huggingface.co/docs/trl/en/reducing_memory_usage)
and [Transformers attention implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_flash_attention_utils.py).
It adds exact-prefix sharing to remove repeated history before packing.
