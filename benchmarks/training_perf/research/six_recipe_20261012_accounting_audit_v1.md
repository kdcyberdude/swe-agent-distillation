# Six-recipe FLOP/MFU and sustained-window audit — 2026-10-12

CPU-only inspection of retained source and JSON receipts. No GPU/API, lease,
queue, service, package or existing-source mutation was performed. Qualification
below follows the requested common post-warm-up 600-second interval and ten
disjoint 60-second reporting windows. Existing aggregate averages do not qualify
that requirement. This audit does not independently revalidate old tensor
payloads, source archives, hardware peaks or numerical/training quality.

## Findings

No inspected recipe has evidence sufficient for the new all-six 10% milestone.
The two 32K SFT runs have useful-work bounds and byte counters for the common
600 seconds, but both fail the 10% minute consistency requirement and lack power
for those exact boundaries. The two inference recipes have no qualified full
600-second prefill-plus-decode record. The two GRPO recipes have no qualified
complete-cycle training MFU record.

| Recipe | Retained 32K common600 useful MFU | Ten-minute-window finding | Qualified ≥10% |
| --- | --- | --- | --- |
| Small SFT | 6.308649–6.528807% | Every minute upper bound <10%; maximum 9.882536% | No |
| Large SFT | 12.131137–12.248570% | Minutes 2,3,6,7,10 have upper bounds <10%; minimum upper 8.312507% | No |
| Small vLLM inference | Unknown | No independent continuous600 prefill+decode receipt | Unknown |
| Large vLLM inference | Unknown | No independent continuous600 prefill+decode receipt | Unknown |
| Small GRPO | Unknown | Task#49 (`fastapi_11355`) lifecycle completed with zero variance and no learner update | Unknown |
| Large GRPO | Unknown | Mixed rewards retained, but no completed learner/full cycle | Unknown |

The accompanying JSON preserves every SFT minute, per-GPU values, receipt hashes,
and milestone assessments. Minute numbers above are one-based reporting windows,
not task numbers. The source's `index` is zero-based.

## FLOP contract and denominator

All six comparisons should retain one explicit accounting version: useful
represented matrix work, one FMA = two FLOPs, divided by the full same-window
wall time including communication, synchronization, host waits and reward time.
This is a useful dense-BF16-equivalent matrix estimate, not instruction counting;
softmax, normalization, RoPE, optimizer and other scalar work are excluded from
the numerator but their time remains in the denominator. Executed replay,
padding, dummy work, discarded output heads and cache hits are separate
diagnostics, never additions to useful model work.

`references.json:3–6,14,23` declares GPUs0–5 as three RTX5090 and three RTX4090:
nominal dense BF16 with FP32 accumulation is [209.5,209.5,165.2,165.2,165.2,209.5]
TFLOP/s, totaling1124.1 TFLOP/s. No sparsity multiplier applies. These are retained
reference ratings; the audit did not reverify the vendor documents. Sources are
the NVIDIA Blackwell architecture report and official4090/5090 product pages
listed at `references.json:15–20`. Board reference power totals3075W; nominal
DRAM bandwidth totals8400 GB/s. Loaded PCIe is recorded as Gen4x16, whose
31.507692 GB/s per-direction encoding reference excludes packet overhead and
does not demonstrate actual P2P throughput. GPU6 is excluded; NVLink is unsupported.

For a window of durationD, hardware MFU =100×sum_g(F_g)/(D×1124.1e12);
per-GPU MFU =100×F_g/(D×peak_g×1e12). Active-allocation inference MFU may also
be reported using the explicitly active cards, as a separate cohort. Shrinking
the denominator must not silently qualify reserved-six hardware utilization.
Weight-only4-bit QAT with BF16 GEMMs remains in this declared BF16-equivalent
cohort; actual low-precision arithmetic needs a separately declared peak/cohort.
Observed BF16 GEMM reference peaks used by older dashboards are diagnostic
references and cannot replace the nominal denominator mid-comparison.

| Recipe | Useful numerator |
| --- | --- |
| Small SFT | For each actual Linear withm rows,i inputs,o outputs:2mio×(1+input-VJP-required+weight-VJP-required). Count original forward once; include LoRA, PLE and selected loss head. Attention addsH×d×allowed-causal-pairs×10 for layer0 or×12 thereafter, reflecting forward and useful backward. Shared-KV projections counted only where executed. |
| Large SFT | Actual410 frozen requested projection shapes:2Tio×1 for frozen layer0q/k/v inputs, otherwise×2 for forward+input VJP. Rank32 q/v LoRAA contributes2Tir×(2 at layer0, otherwise3);B contributes6Tro. Frozen selected head contributes4Svocab×hidden. Attention uses the same10/12 causal/window formula. |
| Small vLLM inference | Forward-only actual uncached query intervals:body linear work per query plus4H×d×allowed-pairs. Small retained geometry includes35layers,20 shared-KV layers, PLE, LoRA32, local512/global attention. Head2×vocab×hidden only for actual committed/delivered rows. |
| Large vLLM inference | Forward-only actual served QAT projection and LoRA shapes/placement, attention4H×d×allowed-pairs and actual committed selected head rows. Derive directly from the served model; never divide an SFT estimate by an assumed training multiplier. |
| Small GRPO | Actual unique rollout forward work + required policy/reference/log-prob forwards + actual useful learner forward/backward passes. Include genuine CPU/tool reward, actor↔learner, optimizer/export/reload and waits in the same cycle time. Zero-variance skip retains behavior and contributes no invented learner work. |
| Large GRPO | Same complete-cycle union, using actual large actor/learner math and wave placement; count required compactor model work when invoked, once. No full-cycle numerator/600-window implementation has been qualified yet. |

Formula sources: `sft.py:270–277,448–462`; `varying_input.py:49–56`;
`research/baseline32k-large-useful-work-v1.py:8–54`;
`research/baseline32k-SFT600-observer-v1.py:42–93`;
`research/baseline32k-small-grpo-cycle-flops-v1.py:24–69`;
`research/baseline32k-inference600-observer-v1.py:29–57,332–357`.
GRPO rows above are the minimum recommended mathematical contract, not an
existing qualified total. Do not use generic6NT for frozen-base LoRA workloads.

## Window implementation and concrete defect

The common600 readers properly keep uncertain boundary work as lower/upper
bounds. `baseline32k-inference600-observer-v1.py:359–428` has a reusable scalar
reader: ten fixed windows, separate whole bounds and allocated/full-six
denominators. It requires stream/time/geometry/head-delivery joins and tests the
lower bound in the whole600 and all ten minutes. It deliberately leaves quality,
bandwidth and power qualification false. Its source-only observer needs actual
runtime binding before any inference or GRPO result can be reported.

`counter_windows.py:48–79` is the older sample-mean clipped-step reader. DRAM
interface-active percentages are not measured GB/s, tensor activity is not MFU,
and arithmetic sample means over step selections do not establish common wall
window averages. Reuse the byte-counter common600 reader instead.

**Defect:** `baseline_32k.py:147–148` sums all `device['windows']` and divides
by10. The counter reader appends ten60-second rows **and an eleventh600-second
whole row** (`baseline32k-large-SFT600-observer-query600-readout-v1.py:64–80`).
The whole row is therefore erroneously included in a ten-minute average:

| SFT receipt | Current dashboard formula | Correct ten60s average | Whole600 lower bound |
| --- | --- | --- | --- |
| Small |31.311292% |28.464440% |28.468521% |
| Large |46.072517% |41.882890% |41.896276% |

Minimal correction: compute the whole600 memory average from the single
`index is None` row for each GPU, or require exactly indices0–9 and average only
those ten rows. The chart's minute indexing is separate and remains correct.
No existing file was changed by this audit.

Both common600 SFT readouts set `common600_energy_joules` and
`minutely_average_board_watts` to null: telemetry lacks NVML query brackets and
loop-energy intervals differ from common600. The dashboard displays a separate
whole-native-loop power (`baseline_32k.py:129–141`), not a same600 measurement.
Do not combine those scopes for qualification. Byte counters are device-wide;
they do not prove direct peer payload or remove graphics/background traffic.

## Other sustained evidence retained without promotion

- Small SFT `e2b-astra-25pct-sustained-resume-20261011-reader-actual-v2.json:4–11`
  records651.176711s and24.886090% average. Its25% threshold fails; endpoint finite
  and numerical/endpoint quality gates remain false. No ten fixed-minute record.
- Large SFT `sft31-current-ten-minute-sustained-resume-20261010-sustained-helper-v1-closed-readout.json`
  records65updates/607.346343s/11.474826% with bracketed full-loop board energy.
  Sustained MFU and quality qualification remain false; this shorter-context
  repeated-corpus cohort does not substitute for the32K record.
- Large SFT `sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-closed-observation-v3.json:127–139,224–238`
  records97updates/600.220139s/17.318354%/1586.319649 input tokens/s and full-loop
  board power1991.835294W. DRAM/PCIe/P2P bandwidth are null. Numerical, quality,
  comparable performance and sustained target remain false. Its interval
  variation receipt uses overlapping seven-update windows of about43seconds,
  not ten disjoint60-second windows, and cannot establish the new requirement.
- Small GRPO `baseline32k-small-grpo-cycle13-actual-readout-v1.json` records
  `LIFECYCLE_COMPLETED_ZERO_VARIANCE_WITHOUT_LEARNING`; useful training MFU=null.
- Large GRPO `baseline32k-large-grpo-cycle-parent-complete-handoff-v2/handoff_result.json`
  retains genuinely mixed rewards[1,0,0,0,0,1] but remains a CPU handoff,
  complete_cycles=0 and MFU=null.

## Minimum next implementation

1. Correct the memory aggregation defect and add a small regression with10 minute
   rows plus the whole row. Keep existing receipts immutable.
2. Bind existing scalar window accounting to actual standalone inference body,
   selected head delivery, cache/query range and per-device stream events.
   Replenish bounded native requests through600s after warm-up; capture both
   prefill and decode and real delivered throughput/TTFT/inter-token latency.
3. Use one common parent clock/barrier and boundaries t0+60k for all GPU useful
   FLOPs, DRAM/PCIe bytes and bracketed NVML power; preserve missing coverage as
   unknown and straddling counts as bounds. Retain per-GPU imbalance/idle data.
4. Join the same measurement into a genuine GRPO actor→reward→learner→reload
   cycle without resetting phase timers. Report phase times plus full-cycle wall
   throughput; preserve correct zero-variance skips but do not replace the
   required learner qualification with an inference-only result.
5. Store source/config/input/allocation receipts and one milestone predicate:
   source/math/behavior qualified, complete600 coverage, all same-window metrics,
   whole lower MFU≥target and all10minute lower MFU≥target. Test missing window,
   repeated/overlapping window, null metric, allocation change and boundary cases.
   Add no global proof pipeline; reuse the existing observers and CPU reader.
