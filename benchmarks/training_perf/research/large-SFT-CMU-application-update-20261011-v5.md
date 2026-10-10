# CMU mega-kernel insights applied to large SFT

Evidence cutoff: 11 October 2026, 01:26 IST. The goal remains active: at least25% useful MFU averaged over600 continuous productive seconds, followed by longer sustained training. Only large SFT is active.

The [complete29-page lecture study](large-SFT-megakernel-CMU-lecture-20261010-v1.md) contains page locators and diagram analysis. The [previous application update](large-SFT-CMU-application-update-20261011-v4.md) retains the complete six-rank profile table and its earlier evidence cutoff.

## The principle to use

A consumer can start as soon as every producer tile it needs has completed. A whole-operator barrier often waits for more data than that consumer requires. The lecture implements this idea with task/event graphs, persistent workers and queues. These mechanisms can reduce pipeline drains and intermediate traffic while retaining efficient matrix products. They also consume scheduling time, registers, shared memory and queue storage. Its reported serving results do not establish a training speedup on our workstation. [CMU lecture, pages13–18,25–29](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=13).

Three conditions must remain separate: required inputs are ready; execution resources allow progress; every consumer has finished before storage is reused. In training, the consumer set includes checkpoint replay, native input VJPs, adapter gradients and distributed reductions. A completed transfer does not retire the buffer. A persistent waiting consumer can occupy resources needed by its producer, so a scheduler needs ready-only dispatch or a demonstrated progress argument.

For attention, row normalization and backward delta require all valid key contributions. Tiling may change when independent rows proceed, but cannot bypass that fan-in. Keep masks, represented inputs and the earned reduction order. Efficient tensor-core products should remain while measured surrounding packing, copies or reductions are fused.

## Our hardware and the limiting path

The learner uses three RTX5090s and three RTX4090s on PCIe Gen4x16; GPU6 stays excluded. The retained inventory has directed P2P access on all30 card pairs, no NVLink and no native peer atomics. Root-fabric traversal is compatible with direct GPU-to-GPU payload transfers. It does not require CPU-RAM staging. The current learner uses GPU-resident packed weights, native GPU kernels and direct P2P with stream/event dependencies. CPU work supplies control and launches. [CUDA multi-GPU semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html).

For fixed useful work, a step cannot beat its largest per-device compute bound, unavoidable device-memory movement, busiest physical-link bound or mathematical dependency path. These bounds require measured bytes and attained rates at the actual shapes. The nominal reference is1124.1TFLOP/s of dense BF16 capacity with FP32 accumulation; it is not proof of an attainable training ceiling. Replay, packing, queue work and communication consume time without increasing the useful MFU numerator.

The current [source-correlated six-rank profile](sft31-current-combined-route-profile-resume-20261010-reader-result-v3.json) shows GPU2/4090 with a6.473s update bracket and4.513s of attributed compute including overlap. Its raw-P2P-alone cell is0.576s. Faster5090s show0.825–1.138s of FSDP-alone residence. This is consistent with uneven represented work and late-rank arrival; it does not prove every collective's cause or physical bandwidth. Removing GPU2's raw-P2P-alone residence alone cannot supply the30.727% elapsed-cost reduction conditionally needed to move17.318% MFU to25%.

This evidence prioritizes whole-example placement and repeated frozen replay work. It does not justify replacing all training kernels with a generic persistent scheduler. Keep tile scheduling and selective fusion available for remaining measured critical-path costs.

## What has now been measured

| Measurement scope | Productive learner interval | Useful MFU | Input tokens/s | Six-board mean power |
| --- | ---: | ---: | ---: | ---: |
| Current continuous observation |97 Adam updates /600.220s |17.318% |1586.320 |1991.835W |
| Fresh original-assignment control |6 Adam updates /36.657s |17.545% |1607.044 |1909.019W |
| Hardware-aware whole-example placement |6 Adam updates /33.728s |19.068% |1746.603 |2023.402W |

These rows have different duration scopes. The two short runs retain the same six global batches, checkpoint, seed, hardware allocation, objective and token normalization; rank placement changes floating-point reduction ordering. They remain provisional. No comparable qualified gain is promoted, and short results cannot establish the600s milestone.

The [control runtime](sft31-current-placement-matching-control-resume-20261011-reader-runtime-closure-v2.json) and [placement runtime](sft31-current-placement-postcheck-recovery-resume-20261011-reader-runtime-closure-v1.json) close genuine six-update accounting, source identities, cleanup and ordered batches. Each has one retained-state finite pass covering351,104,240bytes, with all1320 Adam counters equal6 and terminal state matching the six ordered local shards. Existing outputs were used for these checks.

The placement child completed successfully, but its outer controller used original rank lengths for a packing-volume postcheck and returned exit1. That failure remains retained. A separately reviewed CPU recovery changes only the selected-length lookup and validates every remaining predicate, including42 witnesses. Whole-job board/RSS peak summaries and enforcement-sensor coverage were not saved, so fit remains unknown. Per-rank allocator peaks and productive-interval energy have distinct measured scopes. The control's initial CPU readout rejected a relative review path before actual phases; a reviewed absolute-entry successor closed its existing outputs without rerunning training.

All three rows still hold numerical, pilot training-quality and broader quality qualification. The continuous observation has verified duration/accounting, complete board-energy coverage and seven-update windows17.077–17.591%; it remains below25%. Same-interval DRAM, physical PCIe and P2P bandwidth are unknown. Board energy excludes CPU, RAM and PSU losses. Whole-job time and time to equivalent quality remain separate from these productive-loop measurements.

## The next decision

The [joint placement/replay source packet](sft31-current-placement-replay-combined-resume-20261011-guide-v1.md) combines the two highest-priority mechanisms using one Ready factory and both actual compiler bindings. It preserves exact-input cache freshness, native input VJPs, fresh backward contexts, selected-length accounting and successful/failed consumer joins. Author source proofs are complete; independent review, root admission, memory-fit evidence and an actual matched measurement are still required. The prepared helper/readout work runs on CPU while GPU dispatch remains held for those dependencies.

If this combination earns correctness and fit evidence, measure a bounded full learner screen first, then a continuous interval of at least600 productive seconds. Prepare further exact decoded-weight reuse or stage-local residency only from the remaining measured cost. A flat line or a busy GPU does not prove a hardware limit.

[Active plan](../PLAN.md) · [Browser dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html) · [Machine-readable data](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.json).
