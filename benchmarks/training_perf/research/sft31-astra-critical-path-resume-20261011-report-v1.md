Current large-SFT critical path, 11 October 2026

The measured target gap is **1.126170 seconds/update**, from 5.410240 to 4.284070 seconds at fixed useful work: 26.2874% higher throughput or 20.8155% less elapsed time. The sustained placement/replay run completed 111 genuine Adam updates in 600.536635 seconds at 19.796118% useful MFU against 1124.1 TF/s. Numerical and training-quality qualification remain held. The single same-forward capture is a diagnostic, not a replacement performance baseline.

Evidence identifiers below refer to files under `/home/kd/Desktop/proj/gemma_swe/`; exact absolute paths and SHA256 identities are in the accompanying JSON. No tensor, model, archive or trace payload was read, and no GPU or queue action was taken.

The current source/evidence DAG is:

```text
placement/replay sustained worker → combined worker → gate/up cache binding
  → ReadyV4 fused-pack route → forward-only TwoBufferOwner + LayerProtocol
  → RawOwner native prepared W4 forward / decoded BF16 input VJP
  → grouped gate/up MLP + no nested MLP checkpoint
  → centered-BF16 attention + reusable high/low packs + fused dS packing

fixed original six-example batch / architecture-aware placement
  → each of60 layers: FSDP readiness → raw-layer readiness + byte check
    → start next forward raw gather; fence four FSDP comm streams
    → native QKV/LoRA → centered attention → output projection
    → chunked grouped gate/up + cached frozen outputs → activation/down
  → supervised suffix head/loss with original global target normalization
  → reverse layers: broad FSDP/device joins → synchronous raw gather
    → outer checkpoint replay (gate/up cache hits, attention recomputation)
    → attention VJP + decoded-BF16 frozen projection input VJP + LoRA grads
    → FSDP gradient fan-in / unique gradient norm → clip → Adam → final join
```

Layer boundaries, raw-buffer retirement, FSDP collectives and shared K/V consumers constrain this graph. A future event schedule must preserve complete fan-in and separate input-ready from storage-retired events. The existing implementation intentionally joins all device work at layer transitions; it is incorrect to simply delete these joins. CUDA stream events can encode narrower dependencies, but do not establish that this particular FSDP/raw-collective schedule is safe: [NVIDIA asynchronous execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).

Measured current facts:

| Quantity | Retained evidence / interpretation |
|---|---|
| Diagnostic Adam1 | Six-rank forward 1.666–1.674 s; backward 3.208–3.217 s; clip/validation 38.5–43.3 ms; Adam 7.98–8.51 ms. Rank times include waits and cannot be summed. |
| Native preparation | Per rank1040 native forward and540 repack calls/update from cumulative warm/Adam differences; GPU prepared peak195,084,288 B under306,561,024 B cap; CPU prepared mirror0 B. GPU residency does not imply prepared layout persistence. |
| Raw ownership | 16,473,784,320 B logical packed model; 2,745,630,720 B resident shard/rank, plus two layer buffers; raw peak3,346,366,464 B. |
| Actual gather schedule | `forward_only=true`: warm+Adam237 gathers,118 async forward and118 synchronous backward;119 forward gathers total. Backward all-gather output bytes32,346,832,896 over two passes, or16,173,416,448/pass. Logical remote contribution13,477,847,040 B/rank/pass assuming equal six-way shards; neither number is measured physical link traffic or bandwidth. |
| Synchronization | Warm+Adam476 layer device synchronizations,237 promoted-shard equality checks,960 gate/up input equality checks; these are counts, not exclusive durations. |
| Cache | Rank0 gate/up cache peak11,170,897,920 B including1,241,210,880 B original-input clones;480 hits480 misses over warm+Adam. Already implemented replay reuse must not be claimed again. |
| Frozen backward | Current RawOwner decodes one dense BF16 weight and calls `grad_output.matmul(weight)`, then releases weight.700 private input VJPs/update in this diagnostic. No base-weight gradient GEMM exists. |

Ranked structural hypotheses, not predicted gains:

1. **Narrow the layer dependency schedule, then overlap reverse raw gathers.** This is the first structural screen because the current source and counters show forward-only prefetch and repeated broad joins. Preserve the existing two slots, communicator ordering, represented-byte checks and failed-join retention. An existing backward-prefetch source draft is not evidence that it is active or faster. Savings are bounded by currently exposed gather/join/launch gaps, with overlap credit counted once; this duration is unknown. All remaining target savings would require1.126 s exposed removable time. If attributed entirely to238 joins/update, it requires4.73 ms average removable delay/join; a call count alone does not establish that. Broad synchronization may merely charge already necessary work.

2. **Reduce repeated preparation/decode, subject to memory lifetime.**540 repacks/update are real; RawOwner concatenates raw groups, transposes/copies, repacks Marlin q and permutes scales on current-layer misses. Retaining immutable prepared shards or reusing decoded weights within one backward layer could remove this work, but cannot merely expand full-model caches: rank0 already retains11.17 GB gate/up replay state. Dense MLP matrix5376×21504×2 =231,211,008 B; all three661.5 MiB. Prepared persistence and decoded persistence have different layouts and consumers. Upper bound is exclusive preparation/decode time plus measured eliminated traffic; unknown. Repacks alone would need2.09 ms average removable time/call to supply the whole gap. Preserve same represented BF16 weight and matmul contract before considering fused W4 input-VJP arithmetic.

3. **Fuse/batch current centered attention and pack/reduction work after same-input reference qualification.** The current core serializes query blocks and KV groups, materializes FP32 probabilities, decomposes FP32 P/dS into high/low BF16 terms, and performs separate matmuls with FP32 outputs. Local geometry isQ32/KV16/D256/window1024; globalQ32/KV4/D512. Packs and fused dS already exist. Preserve complete softmax row and grouped/shared-KV gradient sums; splitting keys needs stable global normalization and a justified rounding contract. Attention's current exclusive critical-path duration is unknown. A2× attention speedup can close the target only if affected exclusive time is at least2.25234 s/update,41.63% of sustained time; even infinite speedup needs20.82%. Useful attention FLOP fraction cannot substitute for this measurement, and old stock-ATen profile shares do not apply.

4. **Amortize GPU-to-host equality decisions while retaining fail-closed checks.** `torch.equal` feeds Python conditionals in every gate/up lookup and promoted raw shard check. A GPU-side aggregate status with a justified checkpoint may reduce launch serialization, but requires preserving replay-input equivalence before consuming a cached result, or a checked fallback that avoids consuming invalid data. Do not simply sample or remove checks. The host decision and resulting idle duration are unknown; savings overlap hypothesis1.480 gate/up equality decisions/update alone would need2.35 ms removable delay/decision to supply1.126 s.

5. **Stage-local ownership only if current locality costs justify replacing data parallel execution.** A six-stage/six-example flushed pipeline has only6/11 ideal coarse duty before imbalance and activation communication; two stages×three replicas has2/3. Shared K/V, adapter-version barriers and global normalization complicate placement. This is a larger redesign with unknown benefit, not the next performance claim. The existing stage-local feasibility report supplies dependency and memory cautions; its older profile is explicitly not current evidence.

The smallest next performance decision is one root-admitted current-route exclusive diagnostic with per-layer CUDA event intervals for raw gather readiness, prepared-layout work, decoded VJP, attention and MLP, plus CPU blocked checks and the explicit dependency joins. Use compact aggregates and overlap-aware critical-path accounting; no new long run is justified just to estimate a family share. Continue same-forward numerical qualification independently. Then screen the best measured candidate on matching original batches, followed by600 productive seconds only if the short result and numerical gates justify it.

Zeroing Adam/clip/final-wait in the diagnostic saves only roughly0.053 s (<5% of the sustained required saving), so optimizer micro-tuning is low priority. Phase similarity across ranks does not establish balanced kernels: common joins can hide imbalance. Current DRAM/PCIe bandwidth, exclusive attention time, decode/repack time, device-idle causes and equivalent-quality speedup remain unknown.
