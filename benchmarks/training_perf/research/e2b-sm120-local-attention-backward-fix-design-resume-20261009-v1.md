# Private SM120 backward repair design — source review only

V3 remains rejected. Its forward passes the row-error check but fails strict coordinate checks, and its backward has gross periodic errors. The cheapest next diagnostic is a private **32×32 backward scalar local-mask fallback**, keeping all arithmetic, precision, references and complete storage guards unchanged. No candidate has been implemented or dispatched by this review.

## Why the mask is the leading hypothesis

[The original local mask](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-tile32-resume-20261009-private-v1/flash_attn/cute/mask.py:342) selects its packed R2P path solely from `swap_AB=False`. Its conversion explicitly assumes thread columns `0,1,8,9,...`. [V3's inherited backward layout](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-tile32-resume-20261009-private-v1/flash_attn/cute/flash_bwd.py:310) instead uses four warps in a 2×2 arrangement and permutation `(32,32,16)`.

Under the standard two-column-warp ownership hypothesis, thread columns become `0,1,16,17`. For query row8, the exclusive right limit9 maps to packed index3: it wrongly retains column16. An integer-only model predicts wrong query residues **8–30**, correct residues **0–7 and31**, and additional contributions only to KV residues **16–31**. These boundaries match both retained cases. Actual compiler partition ownership is opaque in this source-only review, so this is a strong causal hypothesis rather than an observed repaired-kernel result.

[The retained localization](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-tile32-resume-20261009-backward-localization-v3-result.json) shows gK/gV failures on exactly the second half of each32-row group (256/512 failed shared rows at513/1025 tokens); output permutation probes do not resolve the errors. Gross gV error depends on P and incoming gradients and cannot originate solely in the dPsum subtraction.

The existing scalar local branch compares partition coordinates with both window boundaries and the sequence limit. In a private fork, change only line342 to:

```python
r2p_local = const_expr(
    not self.swap_AB and not (self.tile_m == 32 and self.tile_n == 32)
)
```

The32×32 backward uses that fallback; the64×32 forward retains its current branch. This narrow private diagnostic does not define a general public policy for all attention layouts. Pin and verify the imported mask module before admission.

## Other layout assumptions inspected

Preprocess, main and postprocess use matching32-row padding (544/1056 padded tokens), matching atom factors2, and128 threads. The SM120 postprocess uses its warp-MMA branch; Hopper's hardcoded64 and TMEM paths are inactive. The preprocess16-thread row reduction divides the32-thread warp, and its accumulation copy-size assertion holds for32×256.

The LSE layout does round its stage stride up to64, but with one stage its logical extent remains32. The reviewed backward loads LSE by matched `partition_C` and vector copies; there is no active ShuffleLSE branch. No specific LSE out-of-bounds address is source-proved. If the mask-only diagnostic leaves periodic errors, P/dScore shared-store and dKV/dQ coordinate ownership are the next bounded localization targets.

## Complete shared storage, including nonoperand fields

All sizes below include Q/K/V/dO, P/dScore, LSE/dPsum, field alignment and final1024-byte struct alignment. Actual `storage.size_in_bytes()` remains mandatory at compile; these are source arithmetic bounds, not compiler receipts.

| Backward geometry, D256, one stage | Complete bytes | 101,376-byte cap |
|---|---:|---|
|32×32, current|70,656|Fits symbolically|
|64×32, existing separate or shared-QV class|107,520|Exceeds|
|32×64, separate|107,520|Exceeds|
|64×64, separate|148,480|Exceeds|

The mask-only fork adds zero shared buffers. Current postprocess's complete alias union is32,768 bytes; all actual guard checks stay enabled.

**Enabling `V_in_regs` alone is unsafe and does not make64×32 eligible.** [The existing shared-QV class](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-tile32-resume-20261009-private-v1/flash_attn/cute/flash_bwd.py:361) retains a separate allocated `sV` field even while execution aliases V onto Q. Also, [the dP GEMM](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-tile32-resume-20261009-private-v1/flash_attn/cute/flash_bwd.py:963) does not pass `B_in_regs`; [the helper](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-tile32-resume-20261009-private-v1/flash_attn/cute/ampere_helpers.py:69) defaults to reloading V from shared memory after Q has reused it. A future true-union route could be91,136 bytes symbolically only after removing that allocated field, plumbing the register operand and verifying its lifetime and layouts. Register pressure, spills and correctness remain unknown; that route is held.

## Qualification and the next cheap operation

The user’s current target is sustained useful MFU above50% across the four recipes for hours. Root’s initial verification criterion is at least2h of productive matched training, assessed in every5min window against full allocated capacity. This mask diagnostic is only a cheap correctness prerequisite for removing SM120 masked local-attention work; it provides no evidence that the sustained target is met.

Reuse the original BF16 operands, incoming gradients, original mask and existing higher-precision references for local513/local1025. Preserve eight query heads sharing one KV head, D256, the previous511 tokens plus self, scale1, dropout0, BF16 tensor-core inputs, FP32 logits/accumulation, unchanged BF16 P/dScore casts and the complete shared-gradient sum. No new FP64 contractions.

Only root may admit the pinned private fork on the original GPU1 UUID. Retain the previous envelope: one CPU worker thread,8GiB host RAM,4,096MiB added board memory,3.5GiB allocator,110-second worker including cold compile/validation,120-second queue and128MiB receipts. The independent CPU readout is bounded to one thread,2GiB and110 seconds. On compile, resource or finite failure, stop and retain evidence.

The decision is whether the single mask seam removes gross periodic backward errors. Check full Y/gQ/shared-gK/shared-gV with the existing coordinate, each-row and exact-zero policy; exact repeat differences remain diagnostics. This is an operation diagnostic, not training or performance qualification.

A repaired backward is insufficient to promote V3: [the strict readout](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-tile32-resume-20261009-independent-readout-v3.json) already has **123,337/281,646 forward coordinate failures**, despite forward row checks passing. Tiny nonzero exact-zero query-row gradients remain a separate problem. Actual model-input qualification, pilot training quality, broader quality and speed remain unverified. The useful-FLOP numerator is unchanged; no speedup or hardware-limit claim is made.

Machine-readable design, source hashes, retained fixture/reference identities, strict summaries and the conditional integer model: [e2b-sm120-local-attention-backward-fix-design-resume-20261009-v1.json](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-sm120-local-attention-backward-fix-design-resume-20261009-v1.json).
