# Resident E2B natural32K SFT

`small_sft_run.py` runs the existing `sft.py` fixed-update loop on physical
GPUs0–5. It preserves the six natural documents, rank32 q/v LoRA, BF16 settings,
assistant target masks, loss, warmup reset, gradient checks/clipping, seed and
continuous AdamW updates. Frozen MLP computation uses the original 1,024-token
chunks; the optimized recipe below reuses outputs across decoder replay.

The default `--candidate baseline` uses original SDPA. The opt-in
`--candidate hybrid` uses `small_sft_attention.py`: dense native forward with
the original local mask, followed by native causal512 backward. Global attention
and the original shared-KV autograd graph remain intact. The mask is an explicit
forward argument and is not saved by the attention Function or registry wrapper.

Add `--attention-cache` only with `--candidate hybrid` to retain the low-level
attention result tuple for the last sixteen local layers. The cache has a
2,300 MiB bound and must consume every retained result exactly once per update.
Enclosing checkpoint replay still executes projections and shared-KV writes.
This wrapper exposes only the measured cache16 composition.

The opt-in `--candidate overlap --attention-cache` recipe passed the sustained
15% milestone on 2026-10-13. It uses overlapping 256-query/768-key native
forward batches with entries copied from the original local512 mask, followed
by the original full-document window backward. Global attention keeps the
native causal primal and uses eight backward key splits on SM89, with the
native default on SM120. The cache retains sixteen local and all seven global
result tuples under a 4,200 MiB bound. Projections, shared-KV writes, MLP1024,
loss, rank32 adapters and AdamW remain in the original training loop.

The maintained implementations are `small_sft_overlap_attention.py`,
`small_sft_global_attention.py` and `small_sft_attention_cache23.py`. Their
overlap arithmetic and cache23 composition preserve the measured recipe.

The opt-in **`--candidate fused --attention-cache`** recipe passed the sustained
20% milestone on 2026-10-13. It uses native FlashAttention for local causal512
attention, retaining HF's BF16 repeat-KV gradient reduction. Global attention
uses the native efficient kernel with eight backward key splits on SM89 and
twenty on SM120. It caches only the seven global result tuples, with no local
results retained, under a 2,000 MiB bound. Frozen RMSNorm uses two Triton kernels
with FP32 statistics, the native multiplication/power derivative chain, BF16
output/gradient casts and FMA disabled. The model, masks, objective, rank32
adapters, resident MLP1024 checkpoints and AdamW remain unchanged.

`small_sft_flash_attention.py` and `small_sft_rmsnorm.py` are byte-identical to
their measured experiment sources. The shared cache additionally supports
selecting zero local layers; replay must still consume every global result
exactly once per update. The original SDPA baseline remains the default.

The opt-in **`--candidate bmm --attention-cache`** recipe passed the sustained
30% milestone on 2026-10-13. `small_sft_bmm_attention.py` retains the native
global causal forward and computes its backward with 1,024-query causal-prefix
GEMMs. A Triton kernel packs probabilities and score gradients into BF16;
per-head K/V gradients accumulate in FP32 and cast once to BF16 before the
original HF repeat-KV reduction. Local FlashAttention, seven global caches,
frozen RMSNorm fusion, resident MLP1024 checkpoints, the six documents,
rank32 adapters, masks, loss and AdamW follow the fused recipe above.

The opt-in **`--candidate optimized --attention-cache`** recipe adds two
changes to BMM. `small_sft_score_attention.py` fuses QK/dP computation with BF16
probability/score-gradient packing and accumulates K/V GEMMs directly into FP32
buffers. Processing one of the eight query heads at a time bounds scratch
memory. The native global forward, FP32 accumulation, per-head BF16 cast and
HF repeat-KV reduction remain in place.

`small_sft_mlp_replay.py` retains frozen native MLP outputs under a 4 GiB bound
and consumes each once during decoder checkpoint replay. Its input VJP keeps
the original 1,024-token chunks, native gate/up projections and GELU derivative;
the down projection supplies its input gradient without repeating its unused
forward result. Decoder projections, shared-KV updates and existing checkpoint
contexts still execute. Attention retains the same seven global tuples under
the existing 2,000 MiB bound. The useful-FLOP ledger stays fixed; replay and
padding never receive useful-work credit.

The opt-in **`small_sft_mixed_run.py --candidate optimized --attention-cache`**
recipe uses FP16 products and accumulation inside frozen MLPs, with BF16 stored
weights, adapters, activation boundaries and native-order VJP rounding. Incoming
MLP products use a fixed internal scale of 1,024; the native optimizer and
clipping remain in place. Fused conversion/GELU epilogues retain the represented
BF16 boundaries. Converted frozen weights have three strong owners, including
their transpose views. The MLP output cache keeps its existing 4 GiB bound.

Its global attention primal streams BF16 operands with FP32 accumulation and
is exposed as an opaque operation so the seven cached outputs are consumed
exactly once. Global backward uses 2,048-query prefixes, grouping two heads on
SM89 and one on SM120. Local FlashAttention, RMSNorm, the six natural documents,
response masks, globally weighted target loss and rank32 q/v LoRA are unchanged.
The wrapper records the actual implementation hashes and compute arithmetic in
each rank's runner receipt.

For this mixed recipe, the original **1,124.1 TFLOP/s BF16-reference MFU** is a
fixed-work speed comparison. It differs from efficiency normalized for the
actual arithmetic. NVIDIA specifies dense FP16/FP16-accumulation peaks of
419 TFLOP/s on RTX5090 and 330.3 on RTX4090, versus BF16/FP32-accumulation peaks
of 209.5 and 165.2. About 46.368% of the original useful work uses the faster
FP16 products, so precision-normalized efficiency is about 0.7682 times the
BF16-reference MFU. Both metrics must be reported; crossing 50% on the reference
metric does not establish 50% precision-normalized utilization.
See NVIDIA's [architecture table, page47](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47).

The opt-in **`small_sft_bf16_balanced_run.py --candidate optimized
--attention-cache`** recipe uses BF16 operands and FP32 accumulation throughout.
It retains the same six full documents, target-weighted loss, rank32 q/v LoRA,
clipping and native AdamW. Its useful-work ledger remains
2,590,246,697,959,424 FLOP/update; extra replay and copies receive no credit.

This recipe addresses the measured compute imbalance and allocator pressure:

- Each RTX4090 sends 12,288 rows of each frozen positionwise MLP to its paired
  RTX5090. The corresponding input gradients return to the original document
  owner without another loss scaling. Full attention contexts stay on their
  original ranks. The pairs are physical GPUs0/2, 1/3 and 5/4.
- The faster card returns its partner's rows before computing its own MLP,
  allowing the partner's attention to proceed. Persistent per-layer receive
  banks and one send/receive workspace per rank prevent NCCL from prolonging
  the lifetime of full-document activation views. Each workspace is 36 MiB;
  each faster card retains at most 1,260 MiB of peer input banks.
- Exact boolean CSR storage replaces the roughly 1 GiB local causal512 mask
  with about 78 MiB. Full-length comparisons against the original HF mask are
  bit-exact on all six document lengths. This remains a fixed unpadded fixture
  recipe, with the original local FlashAttention window and mask semantics.
- The frozen per-layer context projection replays its native computation during
  backward instead of retaining its large RMS input. Full32K output and input
  gradients are bit-exact against the native implementation on both GPU types.
- Frozen MLP GELU/derivative epilogues preserve native BF16 boundaries and reuse
  consumed scratch. Global attention uses the qualified BF16/F32 streaming
  primal, 2,048-query backward prefixes, architecture-specific score packing,
  and one bounded score workspace per VJP. Existing MLP/global output caches
  must still consume every saved result exactly once.
- Independent-head batching processes four heads per global VJP batch on the
  RTX4090s and retains one on the RTX5090s. Query chunks and per-head reductions
  stay fixed. The larger scratch is admitted only with zero allocator retries.

The public entrypoint dispatches to `research/small_sft_util50_head_run.py`.
Its providers and numerical probes are retained under the
`small_sft_util50_` prefix. Short fixed-update runs do not establish sustained
MFU. `research/small_sft_util50_head_controller.py` measures the strict600
interval with142 actual CUDA brackets per update and the original counter,
energy and common-clock guards. It uses per-layer forward/MLP/attention records
and35 decoder projection VJP records. Each projection enclosure waits for both
the original hidden-state and per-layer-input gradients; its exact Linear work
is subtracted from the remaining global residual. These are Tensor hooks with
no new views, copies or CUDA fences. The prospective2ms query cadence retains
every actual NOT_READY/SUCCESS completion bound; it never interpolates work.
`small_sft_bf16_balanced_readout.py` independently
closes all ten minute windows, work conservation, bounded storage, FP32
references, final replicas and the exact update17 quality checkpoint.

The retained R8192 profile shows comparable4.45-second GPU intervals with
**4.40 seconds** of non-NCCL kernel occupancy on SM89 and **3.68 seconds** on
SM120. This diagnostic points to compute imbalance; overlapping NCCL/kernel
intervals are not added together or used as MFU evidence. The R8192 strict600
run completed all integrity checks but missed the unchanged target at
**49.95377–49.96921%**, with a weakest-minute lower bound of **49.67581%**.
The R12288 coarse-bracket run subsequently completed132 updates in604.103
seconds, measuring **50.34805–50.36893%** over common600, with a weakest-minute
lower bound of **49.81636%**. Its average exceeds50%; it does not pass the
unchanged all-ten-minute criterion. Each backward residual record spans about
three seconds, so its conservative boundary interval leaves that work unplaced.
The retained result remains failed; work is never interpolated across a minute.
The subsequent142-bracket/2ms R12288 run measured **50.29199–50.30196%**,
but its weakest-minute lower bound was **49.83635%**. Nine minutes passed;
the sustained milestone remains unqualified for that run.

Increasing the split to R12288 improved the six-update full-SFT screen from
**4.536 to4.481 seconds/update** with no allocator retries. R16384 was slower
at **4.653 seconds/update**, despite passing the same numerical checks, and was
not advanced to quality or sustained qualification. Those retained comparisons
select the measured split rather than assuming nominal GPU peaks alone.

Pure head batching then reduced the six-update screen to **4.468 seconds/update**
with zero allocator retries. Eight-head batches had repeated allocator retries
and were rejected. Both GPU architectures passed the unchanged full32K FP32
forward/dQ/dK/dV gates for the selected grouping. The142-bracket observed screen
also passed conservation, cache, replica and numerical-source joins. These
short screens do not establish the600-second milestone or matched17 quality;
the subsequent qualified run completed133 updates in604.233 seconds, averaging
4.543 seconds/update. Its fixed common600 interval measured **50.72186–50.73291%
BF16/F32 MFU**, with **all ten minute lower bounds above50%** and a weakest
minute of **50.41476%**. Every allocator retry/OOM count remained zero, all400
adapter/Adam tensors were finite and identical across ranks, and the original
work ledger and all raw DRAM/PCIe coverage checks passed. Same-window six-board
energy was **1.645513–1.645860 MJ**. The transient late-run slowdown is included.

The exact update17 snapshot saved inside that sustained interval passed the
unchanged original HF-SDPA44-example/23-repository NLL gate: upper95% delta
**+0.001032**, below **+0.01**. The separate seed11 matched17 endpoint also
passed at **+0.009341**. Full32K same-input FP32 operation gates passed on both
GPU architectures with their original tolerances. The independent
[combined readout](/alex/gemma_swe_artifacts/small_sft50_20261015/util50-head4-qualified-readout.json)
verifies543 source archives, actual completion enclosures, work, counters,
energy, caches, replicas and exact quality endpoints. These are matched17 NLL
pilots; convergence and SWE repair quality remain unqualified.
The [minute plot](/alex/gemma_swe_artifacts/small_sft50_20261015/util50-head4-minute-MFU.png)
shows the actual completion bounds against the unchanged 50% threshold.

A cold-cache public-entrypoint matched17 pilot took **115.770 seconds**, versus
**132.233 seconds** for the unchanged recent optimized BF16 control. Six-board
energy fell from **246.915–246.997 kJ to 220.753–220.835 kJ**, a **10.56–10.63%**
reduction. The exact endpoints passed the original HF-SDPA44-example/23-repo
noninferiority gate: paired upper95% delta NLL **+0.001629**, below **+0.01**.
Both recipes include setup, cold compilation, warmup/reset,17 updates, waits,
state export and teardown. Scoring costs and CPU/RAM/PSU energy are excluded.
This is one timing observation per recipe and a matched17 quality pilot;
convergence and SWE repair quality remain unqualified. See the independent
[whole-job readout](/alex/gemma_swe_artifacts/small_sft50_20261015/util50-head4-wholejob-readout.json),
reproduced by `small_sft_bf16_balanced_job_readout.py`.

## Local prerequisites and scope

The local model directory `models/gemma-4-E2B-it/` and admitted input fixture
`benchmarks/training_perf/research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json`
are required. Models and admitted data intentionally remain ignored, following
the existing benchmark convention. The fixture SHA256 must be
`0c50d3602c63a73c8cca7c553625e6e307a3e71f2c24b6c14e5571e1b87d6fac`;
its six document lengths are 32140, 32101, 32212, 32142, 32078 and 32157.

The attention candidates support this fixed unpadded single-document causal512
mask, BF16 local8:1 attention with D256, scale1 and zero dropout. They are scoped
to this fixture rather than arbitrary masks. Other workloads keep using
their existing entrypoints. Inputs and verifier internals are never added to
the acting model's context.

The optimized global accumulation calls the CUDA 13 cuBLAS library shipped
with the pinned Torch runtime (`2.13.0+cu130`, Git
`cf30153c4c131c8164ee7798e5022d810682e2cb`), using BF16 inputs and FP32
compute/output, with Triton `3.7.1` and cuBLAS `13.1.1.3`. Qualification applies
to this runtime and the SM89/SM120 workstation. Pin `nvidia/cu13/lib/libcublas.so.13` alongside the Python sources
when reproducing the sustained measurement.

## Bounded queue launch

The primary agent owns GPU admission. Submit an exclusive `performance` manifest
through `gpu_queue.py`, using GPUs `[0,1,2,3,4,5]`, 24 CPU threads, four math
threads per worker, 128 GiB RAM, and a 220-second bound for one measured update.
For each additional requested update, add 40 seconds to the bound. The wrapper
allows 1–32 updates, uses a bounded worker alarm and parent-death teardown, and
caps allocation at 30 GiB on GPUs0/1/5 and 23 GiB on GPUs2/3/4.

Set `PYTORCH_ALLOC_CONF=expandable_segments:True` and leave
`CUBLAS_WORKSPACE_CONFIG` and `PYTORCH_CUDA_ALLOC_CONF` unset. Use a unique output
directory on `/alex`; the screen reserves 1 GiB of free space and checks retained
output against that bound. Pin the wrapper, `sft.py`, selected attention/cache
modules, resident MLP binding, fixture, and existing native runtime dependencies
in the manifest. Queue workers invoke the command directly:

```sh
benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 -- \
  benchmarks/training_perf/small_sft_run.py \
  --output /alex/gemma_swe_artifacts/small_sft20_20261013/UNIQUE_LABEL \
  --candidate hybrid --attention-cache --repeats 3
```

For the resident baseline, omit the candidate and cache options. `--profile`
profiles the first measured update on rank2 by default and makes timing
diagnostic. Each rank retains source checksums and a completion receipt with
attention/cache counters, alongside the original loop's gradient and Adam state.

For the qualified 20% recipe, replace the example's candidate with
`--candidate fused --attention-cache`. Pin `small_sft_flash_attention.py`,
`small_sft_global_attention.py`, `small_sft_attention_cache23.py` and
`small_sft_rmsnorm.py` instead of the hybrid/cache16 modules. The original allocation caps,
six-GPU queue admission, CPU/RAM/time bounds and fixture checksum still apply.
The fixed-update wrapper remains a screen; it does not itself measure600s.

For the optimized recipe use **`--candidate optimized --attention-cache`**.
Pin `small_sft_score_attention.py`, its `small_sft_bmm_attention.py` parent and
`small_sft_mlp_replay.py`, alongside the same FlashAttention, cache23 and RMSNorm
modules. The earlier BMM recipe remains available with `--candidate bmm`.
The original six-GPU admission, allocation caps, CPU/RAM/time bounds and fixture
checksum apply.

For the mixed recipe, use the same optimized command with
`benchmarks/training_perf/small_sft_mixed_run.py` as the worker. Pin its actual
providers and their retained research dependencies in addition to the native
wrapper dependencies. The bounded fixed-update entrypoint remains a screen.
`research/small_sft50_sustained_controller_v8.py` runs the strict 600-second measurement
with per-layer CUDA brackets,
and `small_sft_mixed_readout.py` closes its numerical, useful-work, counter,
energy and exact-checkpoint quality evidence. The controller expects the local
PMv5 collector build recorded in
`/alex/gemma_swe_artifacts/small_sft50_20261015/pm-collector-build-v5/CPU-build-config-provenance.json`.

## Qualification and CPU checks

The mixed recipe completed **132 continuous updates in 601.116
measured-loop seconds (4.554 seconds/update)**. Over the exact
common 600-second interval, conservative **BF16-reference MFU was 50.64233–50.66648%**,
and all ten one-minute lower bounds exceeded 50%; the lowest was
**50.00108%**. Communication, waits, observation, update validation and
checkpoint exports remain in the denominator. The original useful ledger is
**2,590,246,697,959,424 FLOPs/update** at the fixed **1,124.1 TFLOP/s** reference.
Precision-normalized useful efficiency is separately **38.89678–38.92092%**;
the higher FP16 compute peak means the reference result does not establish 50%
precision-normalized utilization.

All six trainers and PMv5 collectors finalized successfully, with complete
same-window DRAM/PCIe coverage and immutable counter-image/byte verification.
Six-board energy over those 600 seconds was **1.520875–1.521275 MJ**.
Peak Torch allocation was **21.603 GiB**, with zero allocation retries/OOMs.
Every final adapter/Adam replica was finite and identical across ranks.

Matched 17 external-NLL pilots passed on both training seeds. Seed 7 uses this
run's exact update 17 snapshot; its paired repository upper 95% candidate-minus-
original-native NLL bound is **-0.000070 nats/token**.
The unchanged seed 11 arithmetic pilot's bound is
**+0.003281**, both below the prospective 0.01 margin.
These pilots establish neither convergence nor SWE repair quality.

The independent [mixed closed readout](/alex/gemma_swe_artifacts/small_sft50_20261015/closed_readout.json)
verifies source archives, exact work conservation, every CUDA completion
record, bounded exactly-once caches, both architecture FP32 gates, final
replicas, counter/energy integrity and both quality checkpoints. The
[two-metric minute plot](/alex/gemma_swe_artifacts/small_sft50_20261015/sustained_mfu.png)
shows reference MFU and precision-normalized efficiency separately. Earlier
failed and partial runs remain intact, including the 50.63% average with one
49.90% minute lower bound and the incomplete-capacity capture.

The mixed frozen MLP forward/input VJPs and streamed global attention
forward/q/k/v VJPs passed the original represented-input FP32 policy at full 32K
on both SM89 and SM120. The prospective limits remain 1% forward relative L2,
2% gradient relative L2, and maximum error/reference peak of 10% forward and
20% backward. Narrow-MLP input VJP relative L2 reaches about **1.95%**, close
to its unchanged limit; FP16 is a material arithmetic tradeoff. The last 20
KV-shared layers use intermediate width 12,288; the first 15 use 6,144.

A separate **17-update whole-job pair** compared the public mixed entrypoint
with the current optimized BF16 entrypoint, using seed 7 and independently empty
CUDA/Triton/Inductor compilation caches. Launch-to-exit time improved from
**133.679 to 114.743 seconds (1.165×)**. Conservative six-board energy fell
from **247.447–247.537 kJ to 210.384–210.508 kJ**, a **14.93–15.01%** reduction.
The interval includes imports, model loading, compilation, warmup/reset,
17 native Adam updates, synchronization, final state export and teardown.
It excludes scoring and CPU/RAM/PSU energy; this is one paired timing sample.

Both exact endpoints were scored by the original HF SDPA evaluator on 44
external examples from 23 repositories. Mixed-minus-current-BF16 NLL was
**−0.001895 nats/token**, with paired repository upper 95% **+0.004340**, below
the prospective **0.01** noninferiority margin. All six final adapter/Adam
replicas were finite and identical within each cohort. This qualifies the
matched 17 endpoint pilot, without establishing convergence, SWE repair quality,
or the earliest time to reach a quality target. The independent
[whole-job readout](/alex/gemma_swe_artifacts/small_sft50_20261015/whole_job_readout.json)
joins exact endpoint hashes, source archives, common-native NLL scores and
recomputed board-energy brackets.

The original profile attributed 2.04 seconds of GPU kernel time to frozen MLP
work and 1.86 seconds to global attention. Larger chunks, packed MLP products
and CUDA graphs lost their full-update screens and remain retained. Indexed
completion bookkeeping removes growing history scans while keeping every
immutable CUDA witness. Per-layer observation records 107 units/update, with
bounded retained events and original useful work, to tighten minute-boundary
uncertainty without interpolation. See the
[profile derivation](/alex/gemma_swe_artifacts/small_sft50_20261015/first_principles_readout.json)
and [measured asymmetric scheduling bound](/alex/gemma_swe_artifacts/small_sft50_20261015/asymmetric_MLP_measured_bound.json).
The latter is a transport/compute hypothesis, not an implemented training gain.

The optimized recipe completed **108 continuous updates in 600.194 measured-loop
seconds (5.557 seconds/update)** on 2026-10-15. Conservative useful MFU was
**41.45338–41.47645%** over the exact common 600-second interval, including
communication, synchronization, instrumentation, update checks and the
update-17 checkpoint export. All ten one-minute lower bounds exceeded 40%;
the lowest was **40.48304%**. The useful ledger remains
**2,590,246,697,959,424 FLOPs/update**, divided by the same full-six-GPU peak of
**1,124.1 TFLOP/s**.

All six DRAM/PCIe collectors finalized successfully with complete same-window
coverage and counter integrity. GPU-board energy over those exact 600 seconds
was **1.539820–1.540139 MJ**, excluding CPU/RAM/PSU energy. Peak Torch allocation
was **21.048 GiB**. Every rank recorded **zero allocator retries and zero OOMs**
during the measured sequence.

The preceding BMM profile identified separate global-score packing, FP32 K/V
GEMM-result/add traffic and redundant frozen-MLP checkpoint projections. A first
all-head implementation reached 42.38% in three updates but fell to **38.90%**
over 600 seconds with repeated allocation-pressure warnings. That failed
attempt remains retained. Processing one head at a time reduced peak allocation
by about 1.2 GiB and removed those warnings in the qualified run. Observer
bookkeeping retains all immutable completion records while visiting only
pending/error tickets; its overhead remains in the measured denominator.

The global attention forward and gradients passed the unchanged same-input
native/FP32 policy on SM89 and SM120, including distributions and significant
outliers. Frozen MLP output/input VJPs were bit-exact against native chunk1024
at full 32K for both intermediate widths (6,144 and 12,288) on both GPU types.
All **119 maintained CPU regressions** and **seven measurement/indexing checks**
passed.

Matched 17-update external NLL pilots passed for both seeds. Paired repository
upper 95% candidate-minus-control bounds were **−0.001287 nats/token** (seed7,
from this sustained run's exact update-17 checkpoint) and **+0.005048** (seed11),
both below the unchanged **0.01** margin. The pilots use the original HF SDPA
scorer and 44 examples from 23 held-out repositories. Convergence, repair quality
and whole-job time/energy to equivalent quality remain unqualified.

The independent [closed readout](/alex/gemma_swe_artifacts/small_sft40_20261015/closed_readout.json)
verifies archived sources, the promoted attention body against both GPU oracle
runs, every update's original useful work, all six final replica/Adam states,
exact counter-image hashes, common-window energy and both quality checkpoints.
See the [minute MFU plot](/alex/gemma_swe_artifacts/small_sft40_20261015/sustained_mfu.png)
and [profile-based derivation](/alex/gemma_swe_artifacts/small_sft40_20261015/first_principles_readout.json).
Raw captures, failed alternatives, partial attempts and source snapshots remain
local and intact.

The BMM recipe completed **86 continuous updates in 601.238 measured-loop
seconds (6.991 seconds/update)**. Useful MFU was **32.98394–33.01327%** over
the exact common 600-second interval, including communication and waits.
Every one of the ten minute lower bounds exceeded 30%; the lowest was
**31.77338%**. The useful-FLOP ledger remains 2,590,246,697,959,424 per update.
DRAM/PCIe coverage and counter integrity passed on all six cards; every
collector finalized successfully. Same-window GPU-board energy was
**1.545533–1.545799 MJ**, excluding CPU/RAM/PSU energy.

Profiling the fused recipe measured **4.07 seconds in seven global attention
backward calls**, about 45% of GPU kernel time. Causal-prefix GEMMs reduce that
bottleneck while using bounded temporaries; peak allocation remains about
21 GiB. The simple tiled Triton alternative was numerically valid but slower
and was stopped. Larger MLP chunks provided only a small full-update gain,
so the selected recipe retains MLP1024.

Native and candidate global forward/backward passed the predeclared same-input
FP32 checks on SM89 and SM120, including error distributions and significant
outliers. Matched 17-update pilots used the original HF SDPA scorer on
44 external held-out examples from 23 repositories. Paired repository upper
95% candidate-minus-control NLL bounds were **+0.004280** (seed7) and
**+0.008736** (seed11), both below the unchanged **0.01 nats/token** margin.
These are NLL pilots; convergence, repair quality and whole-job time/energy
to equivalent quality remain unqualified.

The closed source, work-conservation, counter, energy and quality joins are at
[`closed_readout.json`](/alex/gemma_swe_artifacts/small_sft30_20261013/closed_readout.json).
[`final_source_mapping.json`](/alex/gemma_swe_artifacts/small_sft30_20261013/final_source_mapping.json)
verifies the maintained tensor arithmetic against the measured source and
records the expanded-upstream layout guard. All **113** targeted CPU
regressions passed. Raw inputs, unsuccessful alternatives, source snapshots,
training states and counter captures remain local and intact.

The fused/global-cache7 continuous run completed **65 updates in 603.011
measured-loop seconds (9.277 seconds/update)**. Conservative useful MFU was
**24.90170–24.93529%** over the exact common 600-second interval, including
communication and waits. All ten one-minute lower bounds exceeded 20%; the
lowest was **23.58352%**. The original useful-FLOP ledger remains
2,590,246,697,959,424 per update. GPU-board energy over that same interval was
**1.426664–1.427170 MJ**, excluding CPU/RAM/PSU energy.

DRAM/PCIe coverage and counter integrity were independently verified on all
six cards for the entire predeclared 600-second interval. GPU3's full collector
process retained a failure: one timestamp differed by 1 ns on a sample certainly
starting 603.00449 seconds after the common start. Its preceding accepted
samples cover the whole interval and passed two bit-exact stopped-object
sweeps; all contributed metric values and original counter-image hashes match.
The failed full capture remains failed. Qualification applies to the exact
600-second interval, without timestamp/byte tolerance, interpolation or a
fabricated success footer.

The source-pinned performance, operation and quality joins are retained at
[`closed_readout.json`](/alex/gemma_swe_artifacts/small_sft20_20261013/closed_readout.json).
Its independent counter proof is
[`ROI_verified_measurement_v4.json`](/alex/gemma_swe_artifacts/small_sft20_20261013/ROI_verified_measurement_v4.json).
Generated receipts, failed attempts and experimental snapshots remain local
and ignored.

Local FlashAttention and native global split operations passed the predeclared
same-input FP32 forward/backward checks on SM89 and SM120. Frozen RMSNorm
passed real-input FP64 reference checks for all five retained scale/no-scale
cases at D256/512/1536 on both architectures. Matched 17-update external NLL pilots used the
original HF SDPA scorer, 44 examples from 23 held-out repositories, and the
predeclared 0.01-nats/token noninferiority margin. Paired repository upper 95%
candidate-minus-control bounds were **−0.004030** (seed7) and **+0.008480**
(seed11), both within the margin. These are separate quality pilots;
convergence, repair quality and whole-job time/energy to equivalent quality
remain unqualified. The stringent BF16 trajectory policy was not widened.

Profiling the preceding overlap recipe found attention backward accounted for
45.67% of GPU kernel time, with little GPU idle time. Local FlashAttention,
architecture-specific global backward splitting, and RMSNorm fusion address
that measured work and memory traffic. Retaining only expensive global
attention outputs releases memory previously spent caching cheap local outputs.

The overlap/cache23 continuous600 measurement completed44 updates in604.674
measured-loop seconds (13.743 seconds/update). Conservative useful MFU was
**16.82725–16.85816%** over the exact common600 interval; all ten one-minute
lower bounds exceeded15%, with the lowest **15.70788%**. DRAM/PCIe coverage and
immutable counter-image integrity passed on all six cards. GPU-board energy
over the same600 seconds was **1.284495–1.284972 MJ**, including waits.

The closed sources, CUDA completion envelopes, useful-work conservation,
cache consumption, counters, energy and quality provenance are verified by
`research/small_sft15_verify.py`. On this workstation, its report is retained at
`/alex/gemma_swe_artifacts/small_sft15_20261013/closed_readout.json`; generated
reports and experimental source snapshots stay local and ignored.

Both local-overlap and native-global split operations passed the declared
same-input FP32 forward/backward checks on SM89 and SM120. Matched17-update
external NLL pilots used the original HF SDPA scorer,44 examples from23 held-out
repositories, and a predeclared0.01-nats/token noninferiority margin. The paired
repository upper95% candidate-minus-control bounds were **+0.006287** (seed7)
and **+0.008632** (seed11), both within that margin. These pilots are separate
from the44-update performance run; convergence, repair quality and whole-job
time/energy to equivalent quality remain unqualified.

The unchanged stringent BF16 trajectory-comparison policy remains held for
overlap. Floating-point trajectories differ materially; this diagnostic alone
does not prove an arithmetic error, and its tolerances were not widened.

The hybrid/cache16 recipe passed the sustained 10% MFU milestone on 2026-10-13.
The separate measurement controller captured a continuous 600-second interval,
including communication and waits, with these conservative bounds:

- Whole-interval MFU: **10.7321–10.7524%**, versus the original **6.3087–6.5288%**.
- All ten one-minute lower bounds exceeded 10%; the lowest was **10.02795%**.
- The measured loop completed 28 updates in 600.697 seconds: **21.453 seconds/update**.
- DRAM and PCIe counters covered the same interval on all six GPUs. Board energy
  was **1.309681–1.310018 MJ**, including waits and excluding CPU/RAM/PSU energy.

The [closed measurement readout](research/baseline32k-small-sft-hybrid-cache16-closed-readout-v1.json)
verifies archived sources, actual CUDA-event bounds, original useful-FLOP
conservation, collector coverage, energy bounds, and checkpoint provenance.
The fixed-update wrapper above does not itself perform this sustained measurement.

Native and hybrid attention forward/backward passed the declared FP32-reference
checks on both [SM89](../results/training_perf/gpu_queue/jobs/small-sft-mfu-early-attention-hybrid-20261013-v1/worker/result.json)
and [SM120](../results/training_perf/gpu_queue/jobs/small-sft-mfu-early-attention-hybrid-sm120-20261013-v1/worker/result.json)
using the same represented BF16 inputs and incoming gradients. A matched
17-update external held-out pilot also passed: native NLL
was **3.722466**, candidate NLL **3.717756**, and the paired 23-repository bootstrap
upper 95% bound on candidate-minus-native NLL was **−0.000892 nats/token**, below
the predeclared 0.01 margin. This is pilot quality evidence, not convergence or
repair-quality qualification.

The [matched 17-update readout](research/sft_mfu_20261013/matched17_comparison_v3.json)
records **1.670× faster elapsed training** and **45.15–45.21% less GPU-board energy**
for that measured prefix. It includes instrumentation and checkpoint-export
overhead, excludes setup/warmup/final export/scoring, and does not establish
whole-job time or energy to equivalent quality.

The promoted attention and cache logic are byte-identical to their measured
v2/cache sources. CPU checks cover native mask conversion, exact BF16 test-kernel
gradients, checkpoint composition, mask release after backward with output kept,
cache16 consumption and bounds, and reversible registry ownership:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python benchmarks/.venv/bin/python --with pytest \
  python -m pytest -q benchmarks/training_perf/test_small_sft_attention.py \
    benchmarks/training_perf/test_small_sft_attention_cache.py \
    benchmarks/training_perf/test_small_sft_overlap_attention.py \
    benchmarks/training_perf/test_small_sft_attention_cache23.py \
    benchmarks/training_perf/test_small_sft_run.py \
    benchmarks/training_perf/test_small_sft_readout.py \
    benchmarks/training_perf/test_small_sft_rmsnorm.py \
    benchmarks/training_perf/test_small_sft_flash_attention.py \
    benchmarks/training_perf/test_small_sft_bmm_attention.py \
    benchmarks/training_perf/test_small_sft_mlp_replay.py
```

The earlier fused preset passed its 104 targeted CPU regressions and also
completed warmup and one real Adam update on all six GPUs, with all seven
global caches consumed exactly once per update and the original useful-FLOP
ledger unchanged. Its closed source mapping and integration checks are retained
at [`maintained_source_mapping.json`](/alex/gemma_swe_artifacts/small_sft20_20261013/maintained_source_mapping.json).

CPU ATen test kernels validate dispatch/autograd structure, not CUDA attention
arithmetic or performance. Historical snapshots and receipts remain local and
intact; the maintained wrapper imports no ignored experiment runtime beyond the
already allowlisted MLP dependency.

The mixed recipe adds 36 CPU checks for opaque attention-cache consumption,
complete useful-work/event evidence, precision accounting, raw counter prefix
integrity, indexed observer history, actual-versus-qualified attention factory
semantics, collective strict600 stopping, and per-layer work conservation:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python benchmarks/.venv/bin/python --with pytest \
  python -m pytest -q \
    benchmarks/training_perf/test_small_sft_stream_cache.py \
    benchmarks/training_perf/test_small_sft_mixed_readout.py \
    benchmarks/training_perf/test_small_sft_counter_prefix.py \
    benchmarks/training_perf/test_small_sft_observer_scaling.py \
    benchmarks/training_perf/test_small_sft_schedule_binding.py \
    benchmarks/training_perf/test_small_sft_stop.py \
    benchmarks/training_perf/test_small_sft_layer_observer.py
```

The capacity regression crosses the old event limit using the actual constructor
and compiled begin/end/collect guards. A separate six-GPU stress retained 40,000
unique CUDA events on each GPU and verified complete query/close integrity.

The mixed readout retains a false milestone status when any minute's lower
bound misses 50%, even when the full 600-second average exceeds it. The observer stores
real completion-query bounds for each layer; minute-edge work receives no
assumed uniform distribution. PMv5 prospectively discards guard 0 and 1,000 final
complete samples from byte/time credit, while preserving and validating all raw
metric bytes. Every included timestamp must be bit-exact in both stopped-image
sweeps, and the accepted prefix must cover the entire declared 600-second interval.
The extra 15-second collector drain is outside that interval and adds no model
work. The stop protocol uses one MIN all-reduce per update, requiring every
rank's private timer and shared observed clock to pass the unchanged 600-second
guard before export; it replaces the previous rank 0 broadcast.

The BF16 balanced recipe additionally uses targeted CPU checks for changed-input
peer-buffer reuse without returned-value aliasing, globally weighted input VJPs,
native checkpoint/hooks/restore behavior, exact sparse masks, PLE replay,
score workspace layout, row-count selection and the strict controller source
inverse. Its readout rejects missing work, altered peer storage, mask pairs,
replay counts, and numerical errors hidden by a passed flag:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python benchmarks/.venv/bin/python --with pytest \
  python -m pytest -q \
    benchmarks/training_perf/test_small_sft_util50_peer_bank.py \
    benchmarks/training_perf/test_small_sft_util50_peer_bank_binding.py \
    benchmarks/training_perf/test_small_sft_util50_bank12.py \
    benchmarks/training_perf/test_small_sft_util50_compact_mask.py \
    benchmarks/training_perf/test_small_sft_util50_ple.py \
    benchmarks/training_perf/test_small_sft_util50_workspace.py \
    benchmarks/training_perf/test_small_sft_util50_heads.py \
    benchmarks/training_perf/test_small_sft_bf16_balanced_run.py \
    benchmarks/training_perf/test_small_sft_bf16_balanced_readout.py \
    benchmarks/training_perf/test_small_sft_head_readout.py
```

CPU substitutes qualify dispatch and composition; actual full32K FP32
forward/VJP checks on both GPU architectures qualify CUDA arithmetic separately.
The `small_sft_util50_head_controller.py` queue manifest reserves all GPUs0–5,
26 CPU threads,128 GiB RAM,980 seconds and4 GiB output, with the original23/30 GiB
Torch caps and PMv5 collector prerequisites above. Freeze the actual provider,
controller, observer, library and numerical-proof bytes before admission.
