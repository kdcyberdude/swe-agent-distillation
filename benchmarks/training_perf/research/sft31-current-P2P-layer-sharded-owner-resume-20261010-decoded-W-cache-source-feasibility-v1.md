# Default-off decoded-W cache feasibility (large SFT)

A private, one-current-layer BF16 decoded-weight cache is source-feasible and worth a bounded operation screen. It can avoid 290 of 700 decodes per backward without changing the 700 VJPs, incoming gradients, matmuls, BF16 casts, loss normalization or collectives. This is preparation only: no implementation, numerical/performance promotion, GPU execution, queue change or hardware-limit claim.

## Exact retained evidence

The six `layer-protocol-inventory-rankN.json` scalar records from job `sft31_current_P2P_layer_sharded_owner_layer_inventory_resume_20261010_v2` each contain 16,885 CPU dispatch events. This analysis freshly joined their full-file SHA/size against the retained inventory reader's `actual_metadata`, paired every VJP_begin/end, checked all stems against the 410-entry layout ledger, and found identical warm/productive and all-rank multiplicities. Each backward contains 700 calls, 410 unique stems and 60 collapsed layer frontiers in strict 59-to-0 order. These records prove CPU dispatch chronology, not CUDA completion, decoder timing or cache correctness. Normalized support e56439 remains the relevant inventory closure; its old reader's separate MF-alias failure does not supply training qualification. The newer successful V4 binding separately reports unchanged 1,400 private VJPs and 240 layer entries for warm plus productive work; it did not capture per-stem events.

| Projection | Local stems / calls each | Global stems / calls each |
|---|---:|---:|
| down, gate, up | 50 each / 2 | 10 each / 2 |
| q | 50 / 2 | 10 / 2 |
| v | 50 / 2 | absent as a distinct ledger stem |
| k, o | 50 each / 1 | 10 each / 1 |

Thus 290 stems occur twice and 120 once. This is an actual retained count, not a presumed chunk count or a claim that raw-access counts are decoder counts. A cache hit remains a genuine VJP; 1,400 VJPs must remain 1,400 in the current warm/reset/Adam1 experiment.

| Logical decoder work, per rank per backward | Current | One-layer cache | Avoidable |
|---|---:|---:|---:|
| decode calls | 700 | 410 misses | 290 (41.43%) |
| BF16 output materialization bytes | 108,559,073,280 | 58,573,455,360 | 49,985,617,920 (46.04%) |

The repeated decodes' packed-q plus scale logical unique inputs total 14,058,455,040 bytes per rank per backward (`avoided BF16 bytes * 9/32`). Across six productive ranks, avoidable output materialization is 299,913,707,520 bytes and packed unique inputs 84,350,730,240 bytes; warmup has the same counts. These are geometry-derived logical operations, not measured DRAM, L2, PCIe or wire traffic. The decoder has repeated scalar accesses and hardware caching; its exact DRAM traffic needs measurement. All ordinary matmul weight reads and useful FLOPs remain. Forward uses the existing packed native route, so this cache does not remove forward work or any of the current 237 raw gathers/474 device joins.

## Memory and exact seam

Summing unique `2*N*K` for each layer in the actual 410-shape ledger gives 50 local layers of 957,874,176 bytes and 10 global layers of 1,067,974,656 bytes. Set a hard one-layer decoded cap of 1,067,974,656 bytes, plus small metadata; never retain the 58,573,455,360-byte all-layer set. Current sharded V4 maximum board reserved memory is 9,082,765,312 bytes. Adding the full decoded cap conservatively gives a planning figure of 10,150,739,968 bytes, not a measured new peak or proof of allocator fit; record actual allocated/reserved caps before promotion.

The current `OwnerFixedBase.backward` validates owner/spec/generation/reduction flags, obtains owner.raw q/scales, calls decode_weight, validates contiguous BF16 W on the input CUDA device, performs the original reshape+matmul, and deletes W. The decoder computes signed nibble * represented BF16 scale in FP32 and stores BF16 round-to-nearest-even. Only replace the decode allocation/lifetime with a private cache lookup and miss decode; keep the original contraction, shape, flag, dtype checks and return statement byte-for-byte. Do not save W in individual autograd contexts: that would keep many layers alive. Existing matmuls only read W, but the cache must audit W's identity/layout/device/version at hits and keep it private.

Call owner.raw on every hit so immutable descriptor/checkpoint-stat and raw-view identity checks remain. Key by owner generation, explicit current layer, path and stem, joined to the current q/scales identities. A reused allocation address is insufficient: sharded raw buffers can reuse storage after a layer change while owner generation changes only at close. A hit cannot bypass active/current-layer or same-caller-stream guards.

The new cache belongs to the raw owner, separate from native prepared caches. Evict it at the existing new-layer boundary, after LayerProtocol.enter -> drain_FSDP waits and device-wide synchronize, and after the owner's used-stream synchronizations, before old raw/prepared views are dropped and a new layer is allocated. Keep forward59 -> backward59 raw reuse valid: forwards do not create this decoded cache. Do not blindly clear at begin_phase, which has no explicit device join; a bounded old layer can stay owned until the existing next-layer join clears it. Layer/stem/raw identity still bounds any legitimate same-layer reuse. At route close and partial failures, the existing cleanup device join must precede cache release, preserving bindingV2 primary/secondary error semantics and method restoration. Record streams do not by themselves prove readiness on native internal streams; retain the existing device-wide joins. No extra communicator, synchronization, layer entry, FSDP state reset, native alias change or gather is necessary for this initial cache seam.

## Cheapest decision and qualification boundaries

First prove the source inverse and tiny key/eviction/partial-failure semantics with stdlib stubs. Then root may admit one bounded paired operation using the same represented q/scales and actual incoming gradients: uncached decode+matmul versus cache miss+matmul then hit+matmul, including the repeated MLP/q/v stems and maximum global layer. Check exact decoded W and output repeatability, finite/dtype/stride/version/lifetime guards and unchanged original floating-error predicates. Existing numerical references may be reused ONLY after the fixture's represented-input/incoming-gradient and math-contract joins actually pass; this note has neither opened fixtures nor established an existing frozen-weight VJP reference qualification. No new higher-precision contraction is justified solely for an unchanged decode+matmul cache. Attention references alone are not frozen-weight VJP references. Old absolute-accuracy holds stay held.

Operation-screen elapsed time and cache hit/miss/materialization counters resolve whether the decoder savings matter. If promising, one genuine warm/reset/original-batch/Adam1 diagnostic checks counts, finite state and gradients under all six leases; retain matched uncached control only when workload/resource/math contracts match. Full 10-minute useful-MFU and appropriate training-quality evidence remain necessary for the 25% milestone. Time saved is unknown: the cache does not remove matmuls or the synchronous gather schedule, and eliminating 46.04% of decoder output work is not eliminating 46.04% of the training loop. It complements CPU44's checkpoint/inner-MLP work; its hit counts must be rechecked if that fork changes the VJP schedule. Keep this proposal default off and separate from earned configurations.

## Verification scope and resource exception

The exact six-rank count/ledger/source-boundary pass used CPU46/math1, AS512MiB, no numerical framework, tensor, trace, GPU, archive or source-registry reads: 17,113,309 source/scalar metadata bytes and 0.073158342 seconds. Small source-pin refresh for this note is listed below. One later attempted text-reference search had incorrectly combined glob selectors and scanned unrelated research text; logical scan bytes are unknown and may have exceeded the 32MiB source allowance. That search supplied no evidence to this note and was stopped without further broad searches. No actual runtime/GPU/tensor action or source mutation occurred. The scoped analytical evidence remains reproducible; the whole investigation cannot be claimed to have satisfied the source-read cap.

## Pins

All local paths below are under `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/`.

| Source/metadata | Bytes | SHA256 |
|---|---:|---|
| `sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py` | 12082 | `4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98` |
| `sft31_w4_input_vjp_v1.py` | 3331 | `2d71097409168fd2986783852db9e9bddad0e2936af1e3c10ee64056ad2eac6a` |
| `sft31-packed-layer-owner-full-v1-plan.json` | 158670 | `66d30c3938d5008e22e8ddc9813ead02988dd5ea03b88b842415ef80724737f6` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v1.py` | 11068 | `3200c63e0994684f10ecf0f8b200892621196156284910e3f2515e2e61eb436e` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v2.py` | 2479 | `37a092ae2cc8223892a510a259bfc2a724ce36021ac58bfeb3f5e91b18bd373d` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py` | 18559 | `d5640c8f91029939c1a27f91bdf1b32a56ec3be84d78555dc08911d6c34a6edb` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v2.py` | 4053 | `987696fa52f1a78a80a0d0c59f9c5f53e9f9d8f4e3bb60d1a13fce06dde14d71` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-inventory-runtime-binding-support-v2.json` | 42487 | `e56439afdf0f1c01f93307d6efb7651d16e04b2b76086ea80b7d253119dc74cf` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-inventory-runtime-reader-result-v1.json` | 392372 | `4ec42033e4962b707a315f715dc075afdbf5226b8a659ec185b50401c7d19c0b` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-training-runtime-reader-result-v5.json` | 54837 | `2be518ccc58fe31624f22afbfcc8a5f35f71b2b714dfa2d07a4f7e8ddd344c21` |
| `sft31-current-P2P-layer-sharded-owner-resume-20261010-training-runtime-reader-actual-receipt-v5.json` | 3398 | `795305889148ef6aee5203e9170f9b4be73855cd7c1c9fde64de6016625756b5` |

Scalar evidence directory: `/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_P2P_layer_sharded_owner_layer_inventory_resume_20261010_v2/worker/candidate/`; each file 2,755,440 bytes.

| Rank | SHA256 |
|---|---|
| 0 | `dc336f3f7b0bda71ea23d270eaa94fa1aa5afab9ff22adde489ea9282929b38c` |
| 1 | `3a73c2090cd956001e05c607df78c2b3de634ed8800dc59acf5c40875d38e78c` |
| 2 | `be1f0578885c2c37e272ccadf0ffa5a1875ab588b4953fe1952d87270392706a` |
| 3 | `178c64d7256fced749ed8ec19501bad9a343842141f29249b149044afd1065b3` |
| 4 | `b293872390a3202c5341eef5a8376a65e18627057b2c63dcddbbffe6e817cdcd` |
| 5 | `229c44aab2fee93c25710e58c642510f9683315dc06ded576c7d47123b2172ed` |
