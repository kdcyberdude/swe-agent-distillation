# Applying the CMU megakernel lecture to large SFT

Updated 10 October 2026, 15:23 IST. The [full lecture study](large-SFT-megakernel-CMU-lecture-20261010-v1.md) records the page-by-page reasoning and inspected diagrams. This update joins the subsequent experiments and profile. It does not revise the frozen study or its source pins.

## The useful idea

An operation can start when its required inputs are ready. Waiting for an entire layer to finish is sometimes unnecessary. The lecture expresses this through small tasks and completion events, allowing compute and communication to overlap. Efficient work still needs enough independent tiles, data reuse and available registers, shared memory and execution capacity. [CMU lecture, pages 13–18](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=13).

Our application starts with three changes: fuse short dependent attention operations, reduce repeated host dispatch, and prefetch the next layer's packed weights directly between GPUs while the current layer computes. These are separate experiments so that their costs and gains can be identified.

Some dependencies are fundamental. An attention softmax row needs all its valid keys; its backward normalization also needs the complete row reduction. A task scheduler cannot bypass those dependencies. We preserve the existing masks, exact one-key zero rule, FP32 reductions and ordered grouped-query gradient additions. A persistent worker pool also needs a progress guarantee: workers waiting for producers must not occupy every slot that those producers need.

## What our measurements show

The completed, instrumented rank2 update spans **7.939 seconds**. Its tracked GPU work includes **5.031 seconds of compute**, **1.292 seconds of NCCL**, and **1.523 seconds without a tracked GPU event**. These categories and nested scopes overlap; they must not be added into a predicted speedup.

Manual attention forward and backward overlap about **0.540 and 0.557 seconds** of the observed gaps. Raw-layer entry contains **1.071 seconds of NCCL residence**; overall compute/NCCL overlap is only **0.0077 seconds**. This supports testing dispatch reduction and transfer overlap. A single-rank profile does not establish the distributed critical path or the physical limit. The trace was parsed successfully once after a retained parser-capacity failure; it need not be reread.

[Closed profile evidence](sft31-current-attention-centered-BF16-training-resume-20261010-profile-trace-readout-v2.json) and [runtime/source closure](sft31-current-attention-centered-BF16-training-resume-20261010-profile-runtime-readout-v1.json).

## Changes already screened

Reusable BF16 packing, fused dS packing and scoped suppression of deterministic empty-buffer fill each pass all sixteen retained forward/backward component screens on both GPU types. Fused packing also passes exact high/residual rounding checks. Explicit gradient zeros remain. The empty-fill flag and all strict precision flags are restored; resource and cleanup checks pass.

These are **operation-level** results. Their timings are historical diagnostics, with profiler overhead and different runs. They do not establish a comparable learner speedup or full-training quality. The four initial fused-kernel environment failures remain in the receipts and timeline.

[Fused packing decision](sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-decision-v1.md), [empty-fill decision](sft31-current-attention-deterministic-empty-fill-resume-20261010-decision-v1.md), and [root closure review](large-SFT-CMU-operation-closures-root-review-20261010-v1.json).

## Next decisive experiments

The first global attention replay screen now completes on both GPU types. All sixteen retained numerical checks, strict flags, source/runtime ledgers, fit and cleanup pass. Setup costs 0.448/0.262 seconds; peak allocated memory is 2.322 GB, with 3.938 GB reserved. It includes input recopy and owned output copies. Host eager/replay times are 19.103/19.199 ms on GPU0 and 31.263/30.318 ms on GPU3. Replay alone was profiled, so these are diagnostics with unequal observation scopes. The result does not establish a large or controlled gain. [Closed replay decision](sft31-current-attention-CUDA-graph-resume-20261010-decision-v1.md).

Repeated replay and an event-joined consumer remain a [prepared design](sft31-current-attention-CUDA-graph-resume-20261010-graph-next-screen-design-v1.md). Production also needs variable/local geometry and late backward capture: forward cannot require a backward gradient that does not exist yet. Source review caught a failed-join storage-release bug in the initial prototype; its immutable successor retains storage and passes focused failure checks. No production binder is claimed.

In parallel, the [communication design](sft31-current-P2P-two-buffer-prefetch-resume-20261010-design-v1.md) uses two bounded packed-weight buffers and explicit producer/completion/consumer events. One extra buffer needs 300,367,872 bytes per GPU; total live fit remains unknown. All thirty directed training-GPU pairs advertise peer access, while none advertise native peer atomics. Direct data transfer is supported; a remote atomic work queue cannot assume unsupported capabilities. Buffer reuse must wait for every consumer, and all ranks must issue collectives in the same valid order. Readiness must reach FSDP communication streams before their pre-forward hooks issue other-group work; waiting only at the next layer body is too late. Those ordering and retirement contracts remain explicit implementation holds. No tensor data needs CPU staging in this proposed path. [Capability evidence](sft31-current-CUDA-peer-capabilities-resume-20261010-v1.json).

The **25% average useful MFU over at least 600 productive seconds** target remains unmet. The existing sustained receipt is **11.4748% over 607.346 seconds**. The newer centered learner's **15.8039% over 40.695 seconds** is a provisional, shorter, different cohort; it has no qualified comparable gain. More GPU activity, a flat line or a passing operation screen cannot establish the sustained target or a hardware limit.

The [active plan](../PLAN.md) records the next work. [Open the dashboard in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html); its [machine-readable snapshot](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.json) retains all four recipes while optimization focuses on large SFT.
