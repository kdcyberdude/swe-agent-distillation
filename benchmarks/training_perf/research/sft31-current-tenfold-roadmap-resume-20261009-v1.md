# Large SFT: the 10× target and the next decision

Refreshed 2026-10-09T17:06:59.516838+05:30 IST. Source and retained receipt audit only; no GPU job or new training.

The held immutable CPU layout cache pair is the next useful structural milestone. It is ready after root checks live RAM, source pins and exclusive GPU leases. Its source/immutable-input tests are complete; another six-update profiler run is unnecessary. **The gain is unknown, and the cache alone does not establish 10×.**

| Comparable target | Whole child | Training loop | Outside loop | 10× whole-child target |
|---|---:|---:|---:|---:|
| Original dense initializer, same retained pair | 850.283s | 332.865s | 517.418s | 85.028s |
| Current qualified row-only cached6 | 337.498s | 251.446s | 86.053s | 33.750s |

The recorded row-only gain is 2.51937× whole-child rate versus that dense arm and +32.38032% loop throughput. These are different scopes. The upcoming cache pair has a **fresh current row-only control**; its percentage cannot be compounded with old dense, NLL-inclusive, mapped8 or hot7 percentages. Time to equivalent quality is unknown. The current performance receipt reuses an earned scoped pilot; fresh numerical/NLL/broader quality and hardware-limit qualification are absent.

If the current 86.053s outside-loop cost stayed fixed, even a zero-time loop would cap whole-child improvement at 3.92200× versus current and 9.88097× versus original dense. A10× faster loop would take 111.197s whole child (3.03513× current). The original dense10× target is already 1.024s below that fixed nonloop cost. **This is conditional accounting, not a hardware bound or an unconditional cache-candidate ceiling:** the candidate also covers warmup and could change that cost.

| Current whole-child10× budget (conditional, not a prediction) | Nonloop budget | Loop budget | Required loop rate | Required nonloop rate |
|---|---:|---:|---:|---:|
| 10x both measured loop and nonloop residual | 8.605s | 25.145s | 10.000× | 10.000× |
| 5 second nonloop budget | 5.000s | 28.750s | 8.746× | 17.211× |
| 10 second nonloop budget | 10.000s | 23.750s | 10.587× | 8.605× |

The measured setup maximum is 30.244s, but imports/CUDA device/NCCL initialization precede its timer. Setup includes policy/model initialization and input/adapter metadata preparation. Warmup spans 46.740s and its adapter/Adam state is reset before update1. Child launch to first warmup is 36.293s by absolute timestamps; final update to child exit is 2.923s. Those are observed clock scopes, not an exact additive cross-rank partition. Individual import, process-group, initializer and export durations remain unknown. Checkpoint conditioning (2.345s) was already excluded. Final export gathers trainable adapters, not the frozen base weights. Merely excluding startup or warmup from a new timer changes the comparison.

A resident policy could amortize startup, but it must report one-time initialization plus per-job reset, updates and export, and remain a separate scope from fresh-child results. For the original10× target, current work must fit85.028s; for a new10× over current, it must fit33.750s. Neither target has been qualified.

The retained current update6 traces show CPU layout unions23.53–27.56s nested within preparation34.38–35.17s, with6.82–20.40s overlapping no tracked GPU work. **Do not add those numbers or treat overlap as removable time.** Non-NCCL GPU kernel union6.07–8.09s is observed current execution, not ideal compute time or a lower bound. NCCL residency differs strongly by rank; it does not measure PCIe bandwidth or establish an exposed cross-rank cause. The companion/export failure left whole trajectory/final state unknown; no best result was promoted.

The plan is:

1. Measure the frozen exact-byte CPU layout reuse pair. It retains all240 original I32/BF16 input layouts (15.40GiB/rank, extra15.11GiB/rank), while preserving native arithmetic, original one-layer GPU preparation, FSDP and prefetch. The208GiB host budget and live memory gate matter. Whole-child1.5× and2× decision budgets are224.999s and168.749s, using the fresh paired control for actual gain.
2. Reduce setup/warmup as well as loop costs, or measure resident amortization separately. The setup subphase attribution is currently missing; add narrow timers only with a needed candidate.
3. Change frozen-weight gather/packed transfer/decode and async overlap only with exact alias, K-for-V, FSDP/recompute/VJP and ownership contracts. A previous synchronous packed-owner path did not remove CPU layout construction and lost overlap. Quantized checkpoint storage does not prove quantized communication.
4. Screen exact masked/sliding attention and fused precision kernels on affected retained represented inputs and incoming gradients before matched training. Preserve masks, softcaps and shared K=V semantics; masked assistant loss does not permit skipping prompt context.
5. Screen FP8 and hardware-supported lower precision with conversion/scaling/VJP costs included. This model already uses QAT W4 forward/BF16 VJP. The retained NVIDIA support metadata distinguishes SM120/SM89 capabilities; native FP4 is unavailable on SM89. A separate E2B eager FP8 operation was10.5065% slower and rejected; it supplies no large-SFT gain. No FP64 training is proposed.
6. Assess heterogeneous rank assignment and a hardware-specific fused schedule from actual exposed costs, retaining the same global supervised-token mean and update sequence. Current varying-input source rejects balanced assignment, so that route needs a new exact schedule contract. Build a megakernel only where it removes verified costs and fits the residency/communication schedule.

A10× loop with unchanged useful-work counting corresponds to25.578% useful MFU of the existing1124.1TFLOP/s nominal dense BF16 reference, versus2.558% now. That illustrates a reference scenario; it does not prove attainable speed, correct FP8/FP4 capacity, memory/PCIe bandwidth use or a physics limit.

The frozen pair costs at most1440s queue time (2.4GPU-hours),600s/rank and630s/child; it uses the same GPUs0–5,24CPU threads,208GiB RAM and zero new heldout calls. Two arms total12 genuine updates plus2 warmups. Existing semantic tests cannot measure all-rank RAM bandwidth/page-cache contention, warmup or complete-child gain; that is why the pair is useful. Root admission remains the operational gate. After closure, re-rank from actual loop/nonloop/energy/cache/state receipts; keep failures and provisional results visible. Numerical, pilot and broader quality remain separate, and time to equivalent quality stays unknown until measured.

[Machine-readable roadmap](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-tenfold-roadmap-resume-20261009-v1.json) · [Qualified current receipt](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-row-only-cached6-isolated-perf-readout-resume-20261009-result-v3.json) · [Retained profile decision](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-cached6-profile-retained-resume-20261009-decision-v1.json) · [Frozen held cache packet](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-cached6-layout-reuse-resume-20261009-frozen-packet-v1.json) · [Cache admission guide](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-cached6-layout-reuse-resume-20261009-root-guide-v1.md)

All source/receipt SHA256 pins and the arithmetic checks are in the JSON. Frozen packet and qualified readout pins matched; all checks passed. Original/frozen sources stayed unchanged. No dispatch, framework/model import, checkpoint/archive or raw trace payload read occurred.
