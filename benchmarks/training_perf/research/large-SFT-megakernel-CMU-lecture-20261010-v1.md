# CMU mega-kernel lecture: application to the current large-SFT learner

The useful direction is a hybrid: preserve the earned tensor-core attention products, fuse selected surrounding work at a meaningful tile granularity, and express communication dependencies with a bounded stream/event pipeline. A device task scheduler becomes worthwhile only if that region has enough reuse or scheduling benefit to pay for its queues, scratch, barriers and occupancy. The lecture does not establish a speedup for this learner.

This is a source and metadata study. At the study cutoff, the centered learner result awaits root closure; its job completed, but preliminary timing is not treated here as a closed result. No framework, GPU, reference payload or raw trace was read. The PDF was downloaded and parsed once; ten selected diagrams were rendered and inspected. The retained metadata pins and exact page locators are in the companion JSON.

## What the lecture actually shows

Physical PDF page numbers differ from printed slide numbers after page 6. The locators below use both.

| Primary observation | Exact location |
|---|---|
| Operator boundaries drain pipelines; resource saturation motivates mixing work. | [Physical pages 5–6, slides 5–6](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=5) |
| Tasks have fan-in/fan-out events; execution notifies dependent work. | [Page 13, slide 15](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=13) |
| Scheduler warps dispatch to SM workers through task/event queues. | [Pages 17–18, slides 20–21](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=17) |
| Completed attention producers unlock selected matrix products and reductions. | [Page 25, slide 28](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=25) |
| Circular queues and hybrid scheduling have overhead; round-robin and balancing trade costs. | [Pages 26, 29, slides 29, 32](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=26) |
| Reported results concern serving; tuning/portability remains explicit. | [Pages 11, 27–28, slides 13, 30–31](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=27) |

The page-25 animation is the most useful diagram here: dependency completion permits a subset of the next operator to proceed. The page-17 hardware drawing depicts Hopper-style HBM3/NVLink. Its communication picture cannot be transferred directly to this mixed SM89/SM120, PCIe-P2P workstation.

The following reasoning is our application of those mechanisms to the retained learner, rather than a claim that the lecture implements its training backward or optimizer.

## First principles: the unit of readiness is a data tile

A GPU operation needs input bytes, a mathematical dependency and execution resources. A whole-layer barrier conservatively waits for all producer tiles even when a particular consumer needs only a subset. A task graph can remove that unnecessary waiting by recording exactly which producer tiles each consumer requires. It cannot remove a mathematical dependency, make a missing operand visible, or manufacture spare registers, memory bandwidth or tensor-core capacity.

For the retained centered attention contract, a query tile follows

QK → masked logits → row maximum and denominator → P → PV → returned Y.

Backward follows

gO and V → dP; P and dP → delta = sum_k(P_k dP_k);
dS_k = P_k(dP_k − delta); dS/K → dQ; dS/Q → dK; P/gO → dV.

Causal/window masks use absolute query/key coordinates. A row's normalization and delta depend on every valid key. Splitting the key range therefore needs a correct reduction of all partial maxima/sums before consumers use P or delta. Scheduling a consumer merely because one key tile finished changes the result. Recomputing P must retain the candidate's declared algorithm; stock SDPA's internal P is not an interchangeable reference.

The retained manual core uses BF16 represented Q/K/V/gO, FP32 logits/P/dP/delta/dS, and BF16 high/residual products with FP32 outputs. Its VJP approximates the ideal attention derivative under that common-forward contract; it is not the exact derivative of the rounded dual-product/BF16-output program. Operation screens earned evidence for this contract on the retained fixtures, not a proof that rounding disappears.

For GQA, each query head maps to its original KV head. Partial dK/dV contributions must retain ascending FP32 query-head additions and reverse outer-query-chunk accumulation. An unordered atomic reduction would create another arithmetic cohort. The one-valid-key query has exact-zero dQ and its own dK contribution; that fact does not justify zeroing other near-cancellation rows or the total accumulated gradient of key zero.

Training extends the graph through native input VJPs, LoRA gradients, gathers/replay, global reductions, clipping and a genuine Adam update. A static serving graph omits these backward and update dependencies. Variable per-rank T, GQA groups 2/8, D256/D512, masks and original strides must enter task descriptors and tail handling. The retained local fixture is B1/T1924/Q32/KV16/D256/window1024/scale1; global is Q32/KV4/D512/causal/scale1. Neither fixture proves that every production local path has identical feature padding or value-head geometry.

## Tiling, occupancy and why fusion can lose

Tiling controls parallelism, reuse and live storage. Making query tiles larger can reuse K/V and reduce launch count, but expands accumulators and scratch. For scale, a 32-query × D512 FP32 accumulator alone is 65,536 bytes, before logits, reduction state, staging and other live values. Keeping that whole object in registers/shared memory may reduce resident work or exceed a chosen kernel's resources. A feature tile can avoid that footprint, at the cost of another reduction and more tasks. D256 and D512 need separate evidence; identical source syntax is not identical kernel behavior on SM89 and SM120.

A persistent work pool also consumes resources. A worker CTA is a schedulable CUDA block, not a portable guarantee of permanent exclusive ownership of one physical SM. If resident consumer CTAs spin on producer CTAs that cannot become resident, the queue deadlocks. A safe design needs ready-only dispatch or an explicit progress/occupancy argument, including scheduler and communication work. A block barrier cannot synchronize arbitrary blocks. Queue capacity, wraparound and backpressure must remain bounded.

Performance has at least four limits: the critical dependency path, useful tensor-core execution, memory movement, and communication. Fusion helps when it removes redundant writes/reads, packing or launch work without damaging the expensive products. It can lose when it lowers tensor-core tile efficiency, forces new batch packing, increases register pressure or inserts polling/reduction overhead. A fewer-kernel implementation is therefore a hypothesis, not a qualification.

The actual global batching screen illustrates this directly: profile events fell from 2,216 to 872, while GPU3 backward union increased from 20.007 to 21.752 ms. GPU0 changed from 12.373 to 11.897 ms. These historical, separately run diagnostics do not establish a controlled gain on either card. The batched route remains outside the learner.

## Measured priorities and their limits

| Evidence | Retained measurement | Interpretation |
|---|---:|---|
| Old rank2 complete-update marker | 9.475914 s; tracked busy union 8.947575 s (94.424%); idle union 0.528339 s | Busy time is not useful tensor-core throughput. |
| Old rank2 attention backward | 3.181364 s; 120 native instances with grid [1,32,1], 226 registers/thread, 67,840 shared bytes | Attention was a substantial measured cost; the kernel template name is not card identity or padding proof. |
| Old rank2 native forward / prepared | 1.784029 / 0.341424 s; 4,300 / 4,200 GPU events | Native frozen-base work remains a separate cost after attention changes. |
| Old rank2 decoder / raw-layer P2P | 0.144847 / 1.085167 s | Decoder caching has a small source-correlated opportunity; NCCL duration is not measured wire bandwidth. |
| Centered local BW, GPU0 / GPU3 | 11.652 / 15.808 ms GPU union; 33.504 / 32.299 ms host phase | Host-minus-union is uncovered phase time, not a proved launch-starvation delay. |
| Centered local full profiled operation | 4,084 / 4,276 GPU events | Many fills/copies/additions surround the retained products. |
| Centered global BW, GPU0 / GPU3 | 12.373 / 20.007 ms; 2,216 full-operation GPU events/card | Exact retained operation evidence; no multiplication into a full-model speedup. |
| Root-reported historical sustained observation | 11.4748% weighted useful MFU over 607.346 s and 65 real Adam updates | Repeated-corpus stress/training-epoch cohort; training quality unknown. The separately qualified best baseline is 5.3364%. At the study cutoff, the centered learner result awaits root closure. |

Unions overlap and the source regions can nest; their seconds must not be summed into a synthetic update. The old trace's launch/copy/memset API union was 0.232495 s, while synchronization API union was 7.012102 s. The 0.497676 s GPU-idle overlap with no-launch intervals does not prove removable Python overhead. Its source-bound genuine-prefetch region had only 0.000493 s non-NCCL compute overlap. This identifies a question about the pipeline, not its cause.

Even eliminating all tracked idle time from that isolated marker would give only a conditional 1.059× time ratio. Eliminating its entire attention backward marker, under the unrealistically favorable assumption that it is disjoint and fully critical, gives 1.505×. Neither bound predicts the new learner or all ranks. Reaching 25% from the historical stress-cohort observation of 11.4748% requires about 2.18× throughput at the same useful work mix: launch-gap removal alone cannot supply it.

The local metadata reports hundreds of fill, BF16 copy and FP32-add kernels (including 742 float fills, 448 FP32 additions and 387 BF16 copies in the listed aggregates). These counts identify a concrete fusion region. They do not measure DRAM bytes, establish which copies are removable, or prove which gaps are causal. The 3.18 s old native attention number and millisecond retained operation screens have different scopes.

Only original model useful FLOPs receive credit. Checkpoint replay, centered residual products, packing, scheduler work and communication are executed cost, not extra useful numerator. No operation-level result establishes 25% average useful MFU over 600 productive seconds.

## Communication and storage are part of correctness

Start with a hybrid pipeline: issue a bounded preparation/P2P step on its existing valid communication stream, and make the consuming compute stream wait on the proper completion edge. Preserve globally matching process-group operation order. A device completion flag is insufficient unless producer writes and remote data visibility precede the release, and consumers acquire the corresponding completed generation. Tags need step/batch, layer, phase, rank, geometry, retained owner generation and the exact validated view contract; an allocation address alone cannot identify reusable content.

Root's exact-source check records additional integration holds: the current owner clears caches and synchronizes used streams; LayerProtocol drains Work.wait states and device joins around gathers. Async use of different process groups requires the established collective-order/wait contract. NCCL implicit-ordering eligibility does not mean it is enabled or that the application's hook threads have a matched order. Hold the running and global environment stable; future options should be job-scoped and follow an ordering proof. [Primary NCCL communicator documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#using-multiple-nccl-communicators-concurrently) and [implicit-order environment documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-launch-order-implicit) are root-supplied integration references, not a second CPU45 network investigation.

A two-buffer pipeline needs an explicit live frontier and per-card reserve: producing the next layer must not overwrite a buffer still used by any consumer. A queue pop does not release storage. Free raw/native/cache views only after every required FSDP/device/used-stream join returns. If a join fails, retain referenced buffers and preserve the primary and secondary cleanup errors. The owner generation is stable within its current cycle and increments on cleanup; inventing a new generation per gather would break the current contract.

These requirements are missing from a generic “overlap communication” proposal. The lecture's HBM/NVLink diagram supplies no proof for our PCIe topology, NCCL ordering, bandwidth, buffer freshness or failed-cleanup behavior.

## Next bounded experiment

At the study cutoff, the centered learner result awaits root closure. Wait for its closed result and a source-correlated profile before choosing the production bottleneck. If local backward remains material, the cheapest substantial compute experiment is one owned row/tile kernel that combines FP32 delta, centered dS and BF16 high/residual packing after the full P/dP row is ready, while retaining the earned tensor-core products and original ordered GQA/chunk reductions. This targets actual surrounding work and memory traffic instead of replacing all training with a scheduler framework. It creates a new reduction/precision cohort; unchanged numerical gates remain mandatory.

Prepare only the local retained T1924/D256/GQA2/window1024 case first. Source proof must cover absolute masks, full-row fan-in, dtype/output descriptors, scratch frontier, exact-query-zero rule, original order and primary/secondary failure cleanup. No new FP64 contractions, reference generation or adaptive tolerances. If a row reduction cannot preserve the declared numerical policy, stop that candidate rather than relaxing the policy.

The first possible root-admitted operation screen is GPU0 and GPU3, at most two full operations/card with profiling on the second; 60 s worker / 75 s whole job, CPU1/math1, host 4 GiB, allocator 3 GiB, incremental board memory 4 GiB, artifacts 64 MiB and each file 16 MiB. It reuses the exact retained BF16 inputs/gO, original strides/masks/scale and pinned reference. Keep the existing scale-aware forward/backward distributions, bounded worst-row/outlier diagnostics, finite/exact-zero checks, repeat diagnostics, strict flag/workspace restoration and cleanup. D512/global and actual variable-T production paths require their own joined geometry evidence before a learner binder.

A separate communication ablation can test a source-proven one-layer, two-buffer P2P frontier with existing tensor-core kernels. It must first prove globally consistent communication order, consumer events, exact raw-view freshness, peak reserve and final/failed joins. If any contract is unavailable, hold that arm. Do not conflate the compute and communication changes in the first timing comparison.

Neither experiment should compete with a reserved six-GPU learner. After operation evidence, use a bounded genuine FW/BW/update pilot to test the full route; only then consider a matched continuous learner interval ending on a complete Adam update after at least 600 productive seconds. Report the total weighted useful MFU unconditionally, contiguous completed-update window variation, and board-energy timestamps/coverage. Missing same-interval DRAM/PCIe/P2P bandwidth remains unknown. Broader training quality and time/energy to equivalent quality remain separate qualification stages.

The immediate decision is therefore selective tile fusion plus a guarded hybrid pipeline, conditional on the new learner profile. A large persistent megakernel is premature until its tensor reuse, progress guarantees, two-architecture tile efficiency and complete training/storage contracts beat the current kernel route in bounded evidence.
