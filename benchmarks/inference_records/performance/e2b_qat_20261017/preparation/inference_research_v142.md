# Inference hypotheses and decisions — 2026-10-18

These sources were consulted while preparing V130–V143. They motivate bounded
experiments; none establishes accuracy or speed on this workstation. Official
QAT checkpoint hashes, BF16 activations and the32,768 ceiling remain unchanged.

- [vLLM0.30 speculative decoding](https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/)
  and the [original speculative sampling paper](https://proceedings.mlr.press/v202/leviathan23a.html)
  distinguish distribution-preserving verification from its workload-dependent
  performance. Numerical differences still need qualification. V130 validates
  committed-position accounting for one draft; V132's slower short ADK result
  stops its promotion. Native acceptance counters cannot replace useful work.
- [vLLM0.30 dynamic speculation](https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/dynamic_speculative_decoding/)
  describes effective verification batch growth and disables batch-dependent
  draft counts for data-parallel size greater than one. Do not enable its
  adaptive table on the current DP6 layout without a new verified design.
- [SparQ](https://arxiv.org/abs/2312.04985) motivates selective KV reads, while
  [TaylorShift](https://arxiv.org/abs/2403.02920) studies polynomial attention.
  Their experimental quality results do not establish drop-in compatibility
  with this Gemma checkpoint. V138 tests simpler oracle-top128 renormalization
  and centered first-order approximations; both fail. It does not evaluate
  the complete algorithms or rule out every sparse/polynomial approach.
- [vLLM0.30 quantized KV cache](https://docs.vllm.ai/en/v0.30.0/features/quantization/quantized_kvcache/)
  documents FP8 scaling/calibration and backend restrictions. V139 compares
  unit and frozen past-prefix-amax scales using the original represented
  global14 capture. All six K/V precision combinations fail the previously
  declared FP64 representation budget. No FP8 serving change follows.
- [vLLM0.30 b12x support](https://docs.vllm.ai/en/v0.30.0/features/quantization/b12x/)
  does not include the selected dense W4A16 configuration. Do not change the
  checkpoint or install that backend on this basis.
- [Kaggle rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules)
  returned no readable contents in the browser. The repository README and
  retained official harness remain the local evidence for permitted variants.
  The six-GPU workstation experiments do not establish exportable competition
  runtime support.

The next hypothesis is lossless storage rather than approximation. V141 retains
sign/mantissa bits and encodes a per64-value exponent range, with full raw BF16
fallback for wide ranges, subnormals and nonfinite values. Every original KV
bit round-trips. The24.01% prospective read-byte reduction excludes unpacking,
packing writes and cache behavior; allocation increases slightly because the
native stride is retained. V143 must measure exact GPU decode plus a fused
load/checksum proxy on both architectures before attention integration. This
is independent of task-level statistical non-inferiority and sustained MFU.

V143 subsequently passes its exact GPU gate and improves the read/checksum
proxy about1.29/1.31x. V145's native-attention derivative instead slows q1 by
about6.1/4.0x and misses its additional bit-equality gate. Both FP64 computation
budgets still pass. Compiled resource receipts expose255 registers and
nonzero stack versus178–184/zero in controls. A coalesced streaming checksum
does not predict the register and load-layout costs of fused attention. This
candidate stops without a writer or model integration.

[vLLM's CUDA Graphs design](https://docs.vllm.ai/en/v0.30.0/design/cuda_graphs/)
uses token count and uniform-query shape for dispatch and falls back when a
matching captured key is absent. Installed0.30 source confirms the default
512-token cap on these GPUs and the separate addition of speculative uniform
sizes. V120 actually retains57 capture sizes. V148 checks an explicit union
with520/560/600/640; a max-only override would suppress the default uniform
additions. This motivates V149's original four-draft/B128 screen, not a speed
prediction. Capture configuration is not proof of actual graph replay.

[FlashAttention-2](https://arxiv.org/abs/2307.08691) motivates examining attention
work partitioning and occupancy alongside memory traffic. Its A100 results
are not performance evidence for Gemma/global512 on SM89 or SM120. V154 tests
only the pinned native host query tile and warp count, with unchanged kernels
and BF16 arithmetic. Four2048-query or eight1024-query groups use separate31K
KV contexts and exactly8192 actual target queries. The earlier slow q2..5
experiment does not cover these fully occupied prefill tiles. CPU source and
AST-inversion checks pass before GPU admission; task quality and whole-model
speed remain separate requirements.

V154/V157 subsequently expose a hardware resource limit before numerical
checks: M64/8warps needs135,424 shared bytes with the native three-stage
pipeline and131,072 with one stage. Both exceed101,376 bytes. M32/4warps
already compiles and warms at100,608 bytes and is isolated inV159. Changing
pipeline depth does not remove the larger tile's shared-memory floor; no
numeric tolerance is relaxed to work around a resource failure.

The V149640-token graph screen closes below its short reference and is
unpromoted. Its4090 PCIe observations are higher than its5090 observations,
but device-level counters do not identify a transfer's endpoints or cause.
Installed `gemma4.py`SHA256
`16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3`
has no model-specific CPU/offload path; this does not rule out generic
offloading or other transfers. Native GPU-ngram sourceSHA256
`6b304fb5a2b7a2e4b6ac05c90c49d228975a7b1f7d566dc1445f048992163b72`
copies full histories for new/resumed requests and updates resident histories
incrementally. Neither source read establishes the observed PCIe cause or
peer-to-peer traffic. A bounded transfer trace is needed before a layout fix.

[vLLM0.30 FastPrefillHelper](https://docs.vllm.ai/en/v0.30.0/api/vllm/v1/worker/gpu/attn_utils/)
exposes per-step logits-only metadata for KV-sharing fast prefill. Installed
Gemma4 source includes a reduced cross-decoder path. This is a prospective
opportunity only: current observers explicitly reject fast-prefill skipping.
It cannot be enabled while crediting every scheduled query through all35
layers. A future witness must verify actual self/cross-layer query positions,
exclude padded/skipped cross work and qualify native logits/quality before
any MFU or throughput promotion. The flag remains disabled in every current
control/candidate described here.
