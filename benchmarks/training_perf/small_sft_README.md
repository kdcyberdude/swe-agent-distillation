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

## Experimental 70% investigation

The fixed useful ledger and six-GPU BF16/F32 denominator require less than
3.292 seconds per update for 70% MFU. The qualified recipe above remains the
control. New diagnostic workers do not change its public entrypoint:

- `small_sft_prefix_probe.py` screens `small_sft_prefix_forward.py` on the retained
  global-attention capture. Bounded prefix GEMMs replace the streamed primal;
  BF16 probabilities and different softmax reduction order require fresh
  same-input forward/backward qualification before training integration.
- `small_sft_mlp_layout_probe.py` compares contiguous physical transpose storage
  for the three frozen MLP VJP operands. It retains native BF16 boundaries and
  separate input-gradient products/sum, checks full captured inputs against
  FP32, and reports warm and packing-inclusive timings separately.
- `small_sft_embedding_run.py` screens a frozen PLE table on CPU with a bounded
  GPU lookup cache. The tied token embedding/LM head stays on GPU. Input views,
  versions, output aliases, table identity and restoration are checked;
  `small_sft_embedding_verify_run.py` additionally compares every actual lookup
  output coordinate with a fresh table lookup during genuine updates. This is
  a capacity experiment for reducing recomputation, without a speed claim.
- `small_sft_bf16_reduction_probe.py` screens reduced intermediate BF16 GEMM
  accumulations only during the frozen MLP input VJP. This is a separate
  precision candidate; the original FP32 error caps remain unchanged.
- `small_sft_half_recompute_probe.py` instead changes only the two redundant
  gate/up reconstruction products to FP16, retaining BF16 boundaries and the
  three native BF16 input-gradient products. Recomputed work receives no useful
  FLOP credit. This is a separate precision screen, without a training claim.
- `small_sft_paired_recompute_probe.py` keeps BF16/F32 and batches the two
  redundant gate/up reconstruction products with a shared input operand.
  It preserves contiguous separate gate/up epilogue views, the three native
  input-gradient products, their BF16 sum, and the useful forward. The retained
  full-input FP32 dX probe measures warm prepacked weights and per-chunk packing
  costs separately before any training integration.
- `small_sft_cached_mlp.py` retains bounded, one-use BF16 gate/up values and
  consumes them in the native frozen input VJP. CPU checks cover partial-budget
  fallback, separate peer roles, strided/ragged inputs, mutation detection, and
  nonreentrant checkpoint replay. `small_sft_cached_mlp_probe.py` reuses the
  full-input FP32 dX gate and includes copies into owned GPU scratch in VJP
  timing. Producing retained values is outside that component timing; actual
  useful-forward integration, activation lifetimes, host prefetch and full-SFT
  memory/time remain separate gates.
- `small_sft_int8_cache_probe.py` screens lossy storage of gate/up reconstructions
  using fixed 256-element absmax groups, signed INT8 and FP32 scales. Useful
  forward values and all VJP GEMMs retain BF16/F32. The original full-input FP32
  gradient limits apply. `small_sft_int8_cache.py` provides a fused codec, and
  `small_sft_int8_cache_fused_probe.py` checks its decoded bytes and complete VJP.
  CPU tests cover storage, graph release, rounding, owned outputs, ragged inputs,
  independent BF16 autograd and scoped dispatch. Compression remains a separate
  backward-precision candidate requiring actual-model and quality qualification.
- `small_sft_norm_rope.py` fuses frozen Q/K normalization and rotary application
  while retaining the native BF16 intermediate rounding points.
  `small_sft_norm_rope_probe.py` compares forward/backward against FP64 on full
  retained length and records bracketing native timings. Local/single-head
  geometry proxies are explicitly separate from actual model-input evidence.
- `small_sft_attention_schedule_probe.py` screens bounded 2048/3072/4096-query
  schedules and larger head batches using `small_sft_attention_schedule.py`.
  It keeps the BF16/F32 primal and packing geometry, compares every forward and
  gradient coordinate with the retained-input FP32 reference, and measures
  current and candidate schedules. Padding receives no useful-FLOP credit.
- `small_sft_shared_kv_probe.py` screens direct FP32 accumulation into the
  shared K/V gradients, avoiding repeated writes to eight separate gradient
  buffers. `small_sft_shared_kv_attention.py` packs only the small Q/incoming
  operands for these products; score buffers stay in place. Omitting the
  native per-head BF16 cast changes rounding, so passing full-input FP32
  gates is required before model timing or training-quality evaluation.
- `small_sft_forward_resources_probe.py` screens longest-first/head-interleaved
  forward scheduling, output-column splitting, and native 32/64-row, 8/16-warp
  launches on the full retained capture.
  `small_sft_forward_resources.py` keeps BF16/F32 online equations and records
  actual compiled register, spill, and shared-memory requirements. Output
  splitting repeats QK work without useful-FLOP credit. The cheap screen checks
  raw output/LSE bytes and brackets timings with the selected streamed control;
  full FP32 forward/backward qualification is required before training.
- `small_sft_forward_qualify_probe.py --case ...` reuses the original full-input
  FP32 Y/dQ/dK/dV gate for one measured forward winner. Its binding in
  `small_sft_forward_candidate.py` changes only the primal and retains the current
  head4/head1 backward and scratch schedule. Captured values are restored to
  actual model storage layout. Twenty CPU checks cover dispatch, unchanged
  backward code/schedule, admission, and exact layout conversion. GPU admission
  depends on a material gain in the cheaper forward timing screen.
- `small_sft_host_copy_probe.py` measures simultaneous pinned-host copies on
  all six GPUs using 256 MiB device and 512 MiB host buffers per rank. Directional
  phases and untimed byte checks are separated by barriers. Completed payload
  counts, events, CPU enclosures, and full-byte checks establish application
  copy rates; they do not establish PCIe wire traffic or training overlap.
  This is an admission check for exact partial activation offload, before any
  large host cache or SFT integration.
- `small_sft_offload_mlp_probe.py` prepares the next one-layer gate: bounded
  pinned gate/up stores, producer/D2H lifetime protection, and two owned GPU
  staging slots with explicit consumer-completion fences before reuse. It
  compares serial and overlapping H2D/VJP, verifies all transferred bytes, and
  uses the retained full-length wide MLP's unchanged FP32/native gradient gates.
  CPU checks cover ragged chunks, changed banks, native gradients and the fence
  dependencies. The completed six-GPU copy and exact GPU-cache gates admitted
  this bounded CUDA probe on both architectures; useful-forward integration and
  whole-model overlap remain separate gates.

Operation probes require queue-owned GPU UUIDs, pinned retained inputs, and
explicit output directories. Use exclusive GPUs0–5 for complete-update timing;
single-card operation screens may use disjoint leases. Compilation caches and
receipts stay on `/alex`. Stop slower candidates before training or quality
evaluation. A passing operation screen establishes neither a training speedup
nor the 600-second MFU milestone. Investigation receipts are retained under
`/alex/gemma_swe_artifacts/small_sft70_20261016/`.

The retained physical-layout probes passed their captured-input FP32 gates but
showed no material gain for the selected wide MLP geometry. Completed prefix
GEMM forward cases were slower than the streamed control; no training
integration or expensive quality qualification was performed. Partial and
withdrawn attempts remain retained. Two unchanged three-update control
profiles also failed exact endpoint repeatability; byte differences alone
cannot identify a candidate arithmetic error. Direct operation proofs and the
original numerical/held-out quality gates remain necessary.

The PLE capacity screen subsequently completed three updates at 4.471 seconds
per update with unchanged useful work and zero allocator retries. A separate
diagnostic verified all 6,911,027,200 actual PLE output coordinates using raw
byte comparisons. Peak allocation fell by about 3.84 GiB on every GPU; all 400
adapter/Adam tensors were finite and identical across replicas within each
cohort. This closes capacity/lookup integrity, without a new sustained-MFU or
held-out-quality claim. See the local `PLE_capacity_closed_v1.json` receipt.

The representative norm/rotary screen passed its full-length FP64 gates on both
architectures and measured about 5.4–5.5x faster eight-head operations. Actual
model-input verification through `small_sft_norm_rope_run.py --verify` then
passed all 24 dimension/head cases across the six ranks: 1,332,840,960 output
coordinates and the same number of input-gradient coordinates. Forward outputs
were byte-exact with native; gradients passed the unchanged FP64 caps, with
maximum relative L2 about 0.00172. All 400 adapter/Adam tensors were finite and
identical across replicas, caches were consumed, and allocator retries/OOMs
were zero. See `norm_rope_actual_closed_v1.json` in the investigation directory.
The matched six-update pilot then measured 4.286 seconds per update versus
4.471 for the unchanged PLE control, a 4.15% time reduction including inter-update
checks. Its short-pilot useful MFU estimate is 53.77%; sustained qualification
remains the earlier 50.72% result. All 400 state tensors were finite and
byte-identical across replicas within each cohort, all caches drained, and
allocator retries were zero. See `pilot6_closed_v1.json`; a fresh rank2 profile
is queued to select the next bottleneck. Held-out quality remains unqualified
for this candidate.

The forward resource screen rejected all eight variants on each architecture:
native 32-row/16-warp launches, longest-first scheduling and output-column
splitting were all slower than both bracketing controls. Lower register/spill
counts did not produce a speedup. Prepared forward numerical successors remain
unlaunched. Batched MLP gate/up reconstruction passed full-input FP32 checks but
showed no selected-wide gain and is not integrated.

Exact retained gate/up values passed every captured-input FP32/native gradient
check on both architectures and reduced the selected wide VJP component by
about 27–29%, including copies into owned GPU scratch. Separate simultaneous
six-GPU host copies passed all byte checks at 124–128 GB/s H2D and 110–112 GB/s
D2H aggregate enclosed application payload rates. These results admit only the
bounded one-layer offload/overlap gate, without a large host-cache allocation or
training-speed claim. See `component_screens_closed_v1.json`; actual producer
lifetime, model memory/time and quality gates remain required.

The admitted two-slot BF16 offload screen passed all native-byte and FP32 gates
but took about 65 ms for the selected wide VJP, versus 39 ms on SM89 and 29 ms on
SM120 without offload. That integration is rejected; this does not establish a
limit for every cross-layer prefetch policy. See `offload_component_closed_v1.json`.
The fresh fused profile also closed its source/state/cache/allocator gates;
`fused_profile_rank2_attribution_v1.json` records its overlapping scope costs.

A storage-only compression screen, motivated by
[activation-compressed training](https://proceedings.mlr.press/v162/liu22v.html),
then passed all original FP32 gradient gates on both architectures. The fused
codec stores 50.78125% of the original reconstruction bytes. Its maximum relative
L2 gradient error was about 1.05%, below the unchanged 2% cap. Selected wide VJP
time fell from 39.3 to 28.0 ms on SM89 and from 28.5 to 19.8 ms on SM120, including
decompression. Pack time is measured separately; these component results do not
establish whole-update speed, unbiased gradients, or training quality. Fused pack
codes/scales differ from the earlier Torch implementation and were independently
qualified; decoding is byte-exact against Torch for the fused representation.
See `int8_fused_screen_closed_v1.json`.

`small_sft_forward_cache_run.py --verify-cache --resident-cache` connects this
codec to genuine frozen MLP forwards while retaining the original BF16 forward,
checkpoint replay, peer transport, BF16/F32 VJP GEMMs and weighted objective.
Encoded gate/up contexts share a 4 GiB budget on each SM89 card and a 10 GiB
budget on each SM120 card; chunks beyond the budget use native recomputation.
Per-module invocation queues distinguish peer and own-document calls, and every
stored chunk must be consumed once. Seven CPU regressions cover checkpoint
execution, ordering, partial budgets, mutation rejection and teardown.

The three-update actual-input diagnostic passed all 1,712 retained-chunk FP32
checks (maximum relative L2 0.01611), but incurred an allocator retry on each
SM120 card while restoring the frozen PLE tables. It failed memory admission;
see `resident_forward_rejected_v1.json`. Explicitly releasing unused allocator
segments after dropping cache references, before table restoration, then passed
a warmup/one-update recheck: 856 FP32 checks, maximum relative L2 0.01650, zero
pre/post-restoration retries or OOMs, and all 400 finite state tensors identical
across replicas. Counters are never reset. The one-time pool release took
0.36–0.52 seconds and belongs in whole-job accounting. See
`resident_restore_closed_v1.json`. These reference-heavy runs are diagnostic.
The fresh six-update timing pair then passed the original state, source, cache,
work and memory gates: 4.278 seconds/update for the norm/RoPE control versus
4.199 for the resident cache, a 1.84% time reduction and a 54.88% short-pilot MFU
estimate. See `resident_pilot6_closed_v1.json`. Both architectures are being
profiled separately to identify the changed critical path. Sustained MFU and
held-out quality remain unqualified for the cache candidate.

The fixed R16384 rebalance passed its short FP32/transport check, but its
six-update run took 4.387 seconds/update versus 4.199 for R12288 and recorded
two allocator retries on ranks0 and5. It is rejected; the original caps and
zero-retry criterion remain unchanged. See `cache16_pilot6_rejected_v1.json`.

An observation-only run then measured all35 MLPs, peer/own calls and all six
ranks over warmup plus one update. In the last20 shared-K/V layers, incoming
MLP gradients were zero on every source4090 row; only0.23–3.24% of receiver5090
rows were nonzero. The first15 layers use width6144; the shared last20 use
width12288. All state, cache, source and memory checks passed. See
`mlp_density_closed_v1.json`; the diagnostic does not prune computation.

`small_sft_zero_reconstruction_probe.py` subsequently passed all16 original
full-input FP32 cases. Wide VJP time fell30.1% on SM89 and32.3% on SM120,
including row detection, gather, zero allocation and scatter. It omits only
gate/up reconstruction for exactly zero incoming rows; all three original
full-size BF16/F32 gradient GEMMs remain. Dense narrow cases were slower and
are not selected. See `zero_reconstruction_screens_closed_v1.json`.

The bounded `small_sft_zero_reconstruction_run.py --resident-cache` composition
retains every first15-layer context under the same total4/10GiB budgets, with
zero context storage for wide layers. Wide VJPs use the zero-row replay path.
`--verify-cache` checks every actual chunk of the first full warmup against
native and FP32 with the original caps, followed by a genuine Adam update;
references are not repeated after the warmup reset. The expected945 checks
cover all35 MLPs and peer/own contexts. The actual-model gate passed all945
checks over10,366,540,800 input-gradient coordinates, with maximum relative L2
0.01634 under the unchanged0.02 cap. All400 state tensors were finite and
identical across replicas, all caches drained, and allocator retries/OOMs were
zero before and after restoration. See `zero_reconstruction_actual_closed_v1.json`.
The fresh six-update timing pair then passed every original source, work,
cache, replica and pre/post-restoration memory gate: 4.203 seconds/update for
the split-budget cache control versus4.039 for the narrow-cache/zero-wide-replay
candidate, a3.89% time reduction and57.04% short-pilot MFU estimate. See
`zero_reconstruction_pilot6_closed_v1.json`. Scoped rank0/rank2 profiles also
passed their source, state, cache and memory gates. They distinguish peer/own
work and receive waits; annotations add no copies or CUDA fences. Waits are not
automatically recoverable runtime. See `zero_peer_scopes_v2.json`. Held-out
quality was then checked separately; sustained MFU remains unqualified. No host
activation bank is allocated.

Both matched17 seed7/seed11 producers then passed their original initialization,
400-replica-state, cache, transport and pre/post-restoration memory checks. The
common-native external44-example/23-repository NLL checks passed with upper95%
deltas of+0.00330 for seed7 and+0.00569 for seed11 under the original+0.01
margin. Both archived-source bootstraps were independently recomputed. See
`zero_two_seed_quality_closed_v1.json`. These checks exclude the protected129-task
benchmark and do not establish repair quality or convergence, sustained MFU,
or whole-job time/energy to equivalent quality.

The original global-attention operands come from layer4. The bounded
`small_sft_sparse_global_capture_run.py --resident-cache` diagnostic also passed
all original source, replica-state, cache, work and pre/post-restoration memory
gates, capturing actual layer34 operands within the original1GiB output bound.
Layers14/19/24/29/34 each have47 nonzero incoming query rows and2 of504 active
64-row tiles per head; layers4/9 are dense. See
`sparse_global34_capture_closed_v1.json`. No primal-output copy is stored.

`small_sft_sparse_score.py` is a separate operation-screen hypothesis: compute
the full dP product, detect exactly zero incoming query tiles, and omit only
their backward QK reconstruction. All full dQ/dK/dV products and the primal stay
in the existing provider. Five CPU cases pass; explicit SM89/SM120 compilation
and final SASS inspection retain the complete dP loop before the conditional
QK loop for all16 actual full/ragged query chunks on both architectures with
aligned pointers. See `sparse-score-offline-v3/gate.json`. The earlier v2 audit
assumed identical compiler unrolling in both loops and failed its overly strict
static-site assertion; its binaries and rejection receipt remain preserved.
`small_sft_sparse_score_probe.py` restores captured tensor strides and reuses
the original full-input FP32 gates for both current and candidate providers.
All four dense/sparse SM89/SM120 GPU screens passed the original forward/VJP
caps, with maximum relative L2 below0.00490. Sparse full-operation times fell
from0.23138 to0.21378 seconds on SM89 and0.17034 to0.15535 on SM120; dense cases
were2.6–3.4% slower. Weighting two dense and five sparse layers gives an estimated
0.063–0.076 second component saving per update, before synchronization effects.
See `sparse_score_screens_closed_v1.json`. The private
`small_sft_sparse_score_run.py --resident-cache` composition passes two CPU
ownership/source-inverse tests and records the exact kernel binding on each
rank. Fresh adjacent six-update pilots then passed all original state, work,
cache and pre/post-restoration memory gates:4.03288 seconds/update for control
versus3.94631 for the candidate, a2.15% time reduction and58.39% short-pilot MFU.
Both matched17 producers passed their original gates. Common-native external
NLL checks passed with upper95% deltas of+0.00111 for seed7 and+0.00702 for
seed11 under the unchanged+0.01 margin. See `sparse_score_pilot6_closed_v1.json`
and `sparse_score_two_seed_quality_closed_v1.json`. Sustained qualification
remains50.72%; the requested>70% and whole-job time/energy evidence remain open.

`small_sft_shape_profile_run.py` adds operand-shape CPU annotations without
retaining tensor references or changing operations. Both actual rank0/rank2
profiles passed239-source,400-replica-state, cache and original memory gates.
The SM89 trace attributes about0.764 seconds to other kernels, including34
full `[1,32212,35,256]` gradient additions taking0.0633 seconds. Rank32-axis
matrix products total only0.0455 seconds, so they are not the main target.
See `shape_profile_attribution_rank2_v1.json` and the rank0 counterpart.

`small_sft_unbind_inputs.py` changes only the native graph construction:
one `unbind(dim=2)` and tuple indexing replace repeated per-layer slicing.
Decorators remain intact and native code is restored on exit. Three CPU cases
cover exact BF16 forward/gradients, unused layers, checkpointing and actual
native-code restoration. Both GPU types then passed full32K,35-layer routing
checks: all288,619,520 gradient coordinates were value- and byte-identical for
full and partial layer use, with zero allocator retries/OOMs. The complete
native routing component fell from85.81 to1.45ms on SM89 and50.33 to0.93ms on
SM120. See `unbind_routing_closed_v1.json`. The bounded
`small_sft_unbind_run.py` six-update model pilot then passed the original work,
source,400-replica-state, cache and pre/post-restoration memory gates, including
the restored native-code hashes on every rank. It measured3.85048 seconds/update
versus the unchanged prior3.94631 control: a2.43% reduction and59.84% short-pilot
MFU. This comparison is nonadjacent. See `unbind_pilot6_closed_v1.json`.
Its longer quality and sustained qualification remain separate from the
58.39% recipe's completed two-seed NLL checks.

A new R16384 check is justified by the materially changed cache/replay regime:
all narrow contexts now fit, wide reconstruction is mostly elided, and the
latest profiles still show about0.4 seconds of compute imbalance. Moving4,096
additional rows shifts about25.51TF of useful MLP work per pair, preserving the
global work ledger. Predicted cache and peer-bank sizes fit existing quotas;
traffic grows33%, so improvement is not assumed. The earlier slower R16 run
with allocator retries remains rejected. See `unbind16_new_regime_admission_v1.json`.
The new `small_sft_unbind_16k_run.py` passed795 actual FP32 checks over the
unchanged10,366,540,800 input-gradient coordinates, with maximum relative L2
0.01596. All247 source archives,400 replica-state tensors, caches, peer banks,
native-code restoration and original pre/post-memory gates passed. See
`unbind16_actual_closed_v1.json`. Its bounded six-update timing pilot passed
every original gate but regressed to4.03279 seconds/update versus3.85048 for
R12288, a4.73% slowdown. Both forward and backward added about0.09 seconds.
See `unbind16_pilot6_closed_v1.json` and `unbind16_phase_rejection_v1.json`.
R16384 is rejected in this new regime too. Aggregate compute imbalance did not
predict the per-layer critical path. The separate R10240 composition reduces
traffic16.67% and still fits all narrow contexts in the same4/10GiB budgets,
including the32768-token upper bound. Its CPU gate and990 actual-model FP32
checks passed over10,366,540,800 coordinates, with maximum relative L2 of
0.016315 and all original state/cache/peer/memory gates. The fresh adjacent
six-update comparison was flat:3.856934 seconds/update for R12288 versus
3.857501 for R10240. See `unbind10_actual_closed_v1.json` and
`unbind10_pilot6_closed_v1.json`. R12288 remains selected; no quality or sustained
run is advanced for the smaller split.

The separate `small_sft_local_gqa.py` prototype would pass shared K/V inputs
directly to native local FlashAttention. Exact installed Torch revisioncf30153
retains BF16 per-head gradients before summing groups. Six CPU cases pass;
GPU qualification uses the fresh capture below. The historical early local fixture path is
unavailable, so a fresh actual local1 capture is required. Its first reader
assumed dense mask storage and failed on the current exact CSR mask; that
archived error was reproduced on CPU and retained. The CSR-aware successor
passes three CPU regressions and completed as `small-sft70-local1-capture-20261017-v2`.
The fresh capture then passed240 source archives,400 replica-state tensors,
all original work/cache/memory gates and20 exact mask-row checks. See
`local1_capture_closed_v2.json`. The local GQA probe now takes this distinct
cohort through an explicit `--capture` argument, preserves actual strides and
the original full-input FP32 math/tolerances, and checks both native repeatability
and cross-provider bytes. Both bounded SM89/SM120 screens passed the original
full-input FP32 gates for native, current and direct-GQA providers, with maximum
relative L2 below0.00570. Operation time fell6.139 to5.836ms on SM89 and4.134 to
3.945ms on SM120. Y/dK/dV were byte-identical; dQ varied within both providers
as well as between them. See `local_gqa_closed_v2.json`. This is a small
component saving; no model integration, quality or MFU claim is made yet.

The retained rank0/rank2 traces bound the large PLE normalization to only
2.62/4.40ms for its two forward calls and one backward call. A new batched-row
kernel is deferred on that evidence; see `ple_rms_cost_bound_v1.json`.
The separate `small_sft_forward_width.py` component screen varies only the
existing D512 primal's contraction width32/128 and query rows32/64, keeping
eight warps,64 key columns and the same BF16/F32 online equations. Eleven CPU
checks and ten explicit-target, device-hidden compilations passed. All four
choices were slower on both GPU types, despite byte-identical Y/LSE and spill
removal in some choices; bracketed control drift stayed below0.09%.
See `forward_width_closed_v1.json`. No choice advances to training.
The separate low-key-column prototype compiled with16.9KiB shared memory and
122 registers in its smallest case, versus74KiB/255 for the current kernel.
All three choices were20.6–194.3% slower on SM89 and22.9–187.3% slower on SM120,
with bracketed drift below0.26%. See `forward_columns_closed_v1.json`.
No choice advances to FP32 qualification or training.

`small_sft_unbind_profile_run.py --profile --profile-all` captures the current
R12288 recipe on all six ranks in one cohort, adding operand/peer/own CPU labels
and bounded wall/monotonic CPU anchors. Two CPU tests and actual worker CLI
restoration checks passed. The diagnostic completed with265 source archives,
400 finite identical state tensors per rank, and all original work/cache/peer/
memory gates. Its six traces total537.3MiB within the1GiB output budget. See
`unbind_allrank_profile_closed_v1.json`. Unique launch correlations cover every
non-NCCL kernel; existing device synchronizations give nonempty timing-offset
constraints. Combined CPU/GPU intervals span13.9–21.7 microseconds under a
constant-offset model for this capture. Four CPU causality regressions pass;
the first contradiction fixture put its fence before its launch and is retained
as a rejected fixture. See `unbind_profile_clock_bounds_closed_v2.json`.
Cross-rank dependencies and clock-model limitations still need analysis before
critical-path claims. No shape tensors or added CUDA fences are retained.
`attention_memory_feasibility_v2.json` retains a separate, deferred
backward-buffer traffic analysis and primary CUDA/cuBLAS sources; no memory
aliasing model integration or bandwidth speedup is claimed.

The same-cohort MLP/communication join matched all paired NCCL sequence numbers.
Receiver idle gaps concentrate after global attention in forward and before it
in backward; the backward receive enclosure also contains useful computation.
`small_sft_selective_schedule.py` runs receiver own work before waiting only at
those seven stages in each direction. Cached contexts match the unique whole
input shape and chunk, since checkpoint replay recreates tensor storage. Ten
CPU cases cover role order, rematerialized inputs, ambiguity rejection, weighted
transport gradients and constructor restoration. The actual-model gate passed
945 original FP32 comparisons over10,366,540,800 gradient coordinates, maximum
relative L2 of0.01632, with unchanged0.02 cap. All259 source archives,400 replica
state tensors, cache/stage counts and original pre/post-memory limits passed.
See `selective_schedule_actual_closed_v1.json`. A fresh adjacent six-update
pair measured3.846515 seconds/update for control and3.808164 for the candidate:
0.997% less time and60.509% short-pilot useful MFU. See
`selective_schedule_fresh_pair6_closed_v1.json`. Two more CPU composition cases
cover the seed11 and all-rank profiling workers. Both matched17 producers passed
all gates at3.83226 and3.83642 seconds/update. Common-native held-out NLL passed
at both seeds: upper95% deltas+0.00551 and+0.00148 under the unchanged+0.01 margin.
See `selective_schedule_two_seed_quality_closed_v1.json`. The new six-rank trace
also passed288 source archives,400 replica-state tensors and all original
cache/stage/memory limits. Its ordering-aware analysis confirms about9–11ms of
own computation overlaps each selected forward receive and about13ms overlaps
each selected backward receive; later layers absorb part of that benefit.
These local overlaps cannot be added into an end-to-end gain. See
`selective_schedule_receiver_idle_closed_v1.json`. Sustained qualification
remains50.72%; the requested>70% still requires less than3.29184 seconds/update.

`small_sft_alias_zero_probe.py` is a separate traffic-only experiment for three
full gradient GEMMs on verified inactive prefixes from the actual global34
capture. It compares strided and pointer-array cuBLAS calls using regular zeros
and read-only virtual aliases of one initialized physical page. Nine CPU cases
cover the installed ABI, initialization ordering, partial-map cleanup and full
GEMM descriptors. Both GPU screens passed full output-coordinate identity,
source, allocator, lifetime and output-bound checks. The longest-prefix strided
alias gain was only0.93% on SM89 and0.02% on SM120; the small SM89 case was
slower, and pointer arrays selected a much slower long-prefix SM120 kernel.
This consumer-only route is rejected; see `alias_zero_closed_v1.json`. Avoiding
producer stores remains a separate untested hypothesis. The complete attention
VJP must retain full dP and all three remaining gradient products, then pass the
original numerical and training-quality gates before promotion.

The separate `small_sft_layer_rows.py` composition transfers R16384 rows at
global-attention layers and their preceding layers, and R8192 elsewhere, with
the same partition in both directions. Measured MLP service rates put a
compute-only balance at6,834–8,180 rows; this omits communication and attention.
Three CPU cases cover both actual transfer sizes across repeated layers/updates,
weighted VJPs, retained buffers and original cache capacity. The actual-model
gate passed939 FP32 checks over10,366,540,800 coordinates, maximum relative L2
0.01640, with all original state/cache/transport/memory limits. Its fresh adjacent
six-update pair was flat:3.80500 seconds/update for the unchanged qualified
control versus3.81002 for the candidate. The per-layer split is rejected; see
`layer_rows_actual_closed_v1.json` and `layer_rows_pilot6_closed_v1.json`.

`small_sft_forward_state.py` tests FP16 storage of the online numerator between
key blocks, retaining BF16/F32 matrix products and FP32 softmax/normalization.
Three CPU sanity/source tests and six device-hidden SM89/SM120 compilations
passed; inspected MMA instructions remained BF16/F32. Both32/64-row choices
were6.7–37.2% slower than both bracketing controls on the actual full-length
capture. Native Y relative L2 was about0.00323 and LSE was byte-identical; this
does not substitute for the original FP32 gradient gates. Both choices are
rejected before further numerical or training qualification. See
`forward_state_closed_v1.json`. The qualified recipe keeps FP32 numerator state.

`small_sft_gradient_layout.py` builds independent direct VJP callbacks for
operation screens, avoiding global custom-op registration replacement. CPU
ownership/source/ABI checks passed for both architectures. Transposed FP32
dK/dV storage was8.6–13.4% slower on SM89 and3.5–4.1 times the control runtime on
SM120. Aligning its physical leading dimension removed the large SM120 penalty,
but remained1.5% slower there and13.1% slower on SM89. Both layouts are rejected;
see `gradient_layout_closed_v1.json` and `gradient_layout_closed_v2.json`.
The larger backward packing contraction BK64 retained full dP before conditional
QK in all32 compiled captured prefix shapes. The original parser missed the
positive-predicate branch on the ragged SM89 shape; that failure remains
preserved, and five parser regressions cover both senses, loopback, ambiguity
and missing boundaries. Sixteen unchanged binaries were reused byte-for-byte.
The actual dense/sparse full-VJP screens passed native-difference and original
memory limits, but the two-dense/five-sparse component estimate worsened0.54%
on SM89 and1.93% on SM120. BK32 remains selected; see
`gradient_pack64_compile_closed_v1.json` and `gradient_pack64_closed_v1.json`.

`small_sft_forward_gqa_rows.py` groups eight shared-K/V query heads inside each
64-row tile to make query loads contiguous. Three CPU cases verify address
coverage, valid key-loop counts, causal outputs and weighted Q/K/V gradients.
Actual full-length Y/LSE were byte-identical on both GPU types, but runtime was
0.55% slower on SM89 and1.46% slower on SM120. This route is rejected before
further numerical or training work; see `forward_gqa_rows_closed_v1.json`.

Read-only CUDA capability queries confirm generic compute-data compression on
both tested GPU types, without creating contexts or allocations. See
`compression_capability_closed_v1.json`. `small_sft_compressible.py` prepares
explicitly owned DLPack CUDA storage that requests and verifies that allocation
flag. CPU build/import and representative raw-bit/view/stream/thread lifetime
gates passed on both architectures, including every BF16 bit pattern, FP32
special values and complete zero-buffer round trips. All handles received the
requested flag and released without leaks or cleanup errors. See
`compressible_gate_closed_v1.json`.

The allocation-only full-attention VJP retained every gradient byte. Sparse
backward improved12.75% on SM89 and6.63% on SM120 against the earlier bracket;
dense backward was flat on SM89 and improved0.62% on SM120. These component
times do not establish a training speedup; see `compressible_attention_closed_v1.json`.
`small_sft_compressible_run.py` preserves the selected R12288 recipe and opaque
operations while substituting only P/dS and FP32 dK/dV scratch. All matrix work,
stores, geometry and dtypes remain. Nineteen CPU integration cases passed.
The six-rank diagnostic passed945 original FP32 checks over10,366,540,800 MLP
gradient coordinates, with maximum relative L2 of0.01642. All400 adapter/Adam
tensors were finite and identical across replicas. Caches, native-code
restoration, three verified handles per rank, zero cleanup errors and
conservative combined Torch/external peaks passed the original23/30GiB limits;
see `compressible_actual_closed_v1.json`.
The fresh six-update pair then improved3.81019 to3.72362 seconds/update,
including inter-update checks: **61.88293% useful MFU**, a2.2721% time reduction.
Both cohorts passed the original state/cache/source/memory checks; see
`compressible_pair_closed_v1.json`. Both original matched17 training runs for
seeds7/11 completed and passed their state, source, cache, initialization and
memory readouts. Both held-out NLL gates passed: upper95 deltas were
+0.00135 and+0.00776 against the unchanged+0.01 margin. The original common
HF-SDPA scorer,44 examples,23 repositories,2,850 targets and10,000 repository
bootstrap draws remain fixed; see `compressible_two_seed_quality_closed_v1.json`.
The best short-pilot recipe with both quality seeds passed is now61.88293%.
The sustained best remains50.72186%; there is no70% or new600-second qualification.

`small_sft_partial_heads.py` prepares an independent H7/H1 component screen for
the measured attention-service imbalance. Eight CPU cases cover both GPU
architectures, ordinary/compressed storage, exact arithmetic-source inverses,
three-head remainder batches and output addressing. The full dP/dQ/dK/dV
products, per-head BF16 casts and primal math remain. All four GPU screens
passed; the intended H7-on-SM89 and H1-on-SM120 configurations matched their
own architecture's full-eight-head Y/LSE and all per-head gradient bytes.
H7 reduced component time about12%; H1 costs about9ms forward and12–15ms
backward on SM120. See `partial_heads_compute_closed_v1.json`. H7 keeps original
input strides, while H1 represents packed received inputs; these compute-only
times exclude packing and transfers. Mixing heads from different architectures
still requires the original full FP32 gates, including the shared-K/V sum.

`small_sft_head_pair_probe.py` queues a physical0/2 full-forward/VJP cost screen
with packing, actual NCCL transfers, output assembly and one-use peer context.
All six GPUs retain their original visibility and exclusive lease; four idle
ranks wait through a CPU Gloo barrier outside timing. The transport CPU case
passed repeated calls, two independent weighted documents, retained output
bytes and native head-major gradient strides. This prototype supports one
in-flight attention context and equal-length fixtures. It is not a training
binding; heterogeneous document lengths and seven retained global contexts
remain future requirements if paired timing succeeds.

The first eager-group paired screen passed all bounds and native gross checks
but was13.9% slower on dense and21.9% slower on sparse attention. Its runtime
warned that eager unbatched P2P calls serialize on the group, while the actual
SFT uses lazy group initialization. Matching that lazy setup improved the
weighted median but worsened the weighted mean3.97%; it is rejected. Singleton
batched P2P made dense timing stable and faster, but sparse samples still
alternate by about60ms and its complete weighted mean fails the unchanged gate.
See `head_pair_closed_v1.json`, `head_pair_lazy_closed_v1.json` and
`head_pair_batched_closed_v1.json`. Every sample remains in the comparison;
fast samples alone never qualify a gain. No head-transfer training integration
or new numerical/quality qualification follows these failed cost screens.

`small_sft_head_pair_profile_probe.py` completed one sparse CPU/CUDA diagnostic
trace with provider/send/receive/wait scopes and calibrated GC timestamps.
Two CPU cases verify async delegation and unchanged explicit CUDA fences.
Shape recording is disabled to avoid profiler tensor retention. All six ranks
exited successfully with the original numerical and allocation checks. The
seven paired samples became consistently about176ms under profiling; the
original60ms bimodality did not reproduce. Two generation2 GC collections per
rank took49–61ms immediately before the trace anchor, suggesting a host-GC
hypothesis without establishing its cause. These timings remain diagnostic.
`small_sft_head_pair_timeline.py` correlates CPU launch scopes with GPU activity,
reports overlapping spans as unions, and aligns GC timestamps to the CPU trace;
its regression and readout passed for all 42 samples, with no unmapped GPU
activity inside their spans. In the seven paired samples, source-rank NCCL
activity lasted22.6–23.1ms and overlapped computation for22.3–22.9ms. The
receiver had10.7–11.6ms of NCCL activity, including about5.15ms of overlap.
GPU gaps totaled under0.52ms per sample; all recorded GC events preceded the
trace anchor. This fast trace does not explain the unprofiled60ms stalls;
see `head_pair_timeline_closed_v1.json`.
`small_sft_head_pair_gc_v2_probe.py` prepares
an unprofiled repeat with passive GC callbacks. Its windows use the original
measured wall-time endpoints: event-record time is included and later event
bookkeeping is excluded. A synthetic regression inserts60ms after the wall-time
capture to check that boundary. Both source/fence and endpoint regressions
passed, along with CLI help, before the corrected GPU diagnostic was queued.
The earlier GC probe and CPU result are preserved, but its GPU preparation
helper was superseded before GPU admission. Native collection, transport,
tensor math, timing boundaries and explicit device fences remain unchanged.

The unprofiled GC diagnostic completed successfully and reproduced the
175–176ms /235ms paired timing modes, with zero GC events on either rank.
All21 windows per rank match the original measured endpoints. Native gross
checks, the12GiB combined allocation limits and cleanup passed. Its complete
candidate mean was201.37ms against controls near193ms, so it does not qualify
a gain; see `head_pair_GC_v2_closed_v1.json`. GC is ruled out for these observed
stalls, and no collection-policy change follows.
`small_sft_head_pair_stage_probe.py` prepares a diagnostic using28 preallocated
current-stream events around the original provider, request-creation and
request-wait calls. It reuses those events and reads offsets after the original
end synchronization and wall capture. These markers locate compute-stream
delays; request-creation spans do not measure NCCL kernel duration. Three CPU
cases passed async weighted ownership/strides, event reuse and unchanged
explicit fences, plus CLI help, before GPU admission. Instrumented times remain
diagnostic and cannot promote MFU.
The GPU-marker diagnostic also completed successfully, with all seven paired
samples at175.6–176.2ms and zero GC events. Its markers stayed within the
original sample intervals, but the slow mode was again absent; see
`head_pair_stages_closed_v1.json`. A host-only variant now removes every added
CUDA event, record and elapsed-time read while retaining the exact tested
provider/request/wait wrappers. Its three CPU protocol, clock and fence cases
passed, along with CLI help. The GPU diagnostic reproduced the slow mode with
zero GC events. All observed calls finished within15.36ms on rank0 and3.67ms
on rank2, including the235ms samples. The extra delay follows host submission;
these timestamps do not locate the particular device wait, kernel or async
communication progress delay. See `head_pair_host_closed_v1.json`.

`small_sft_head_pair_marker.py` separately prepares a runtime candidate with one
preallocated stream event recorded after each peer request. It performs no
timing queries or post-measurement processing, so all five recurring records
per paired forward/VJP are inside the original cost interval. Two CPU cases
passed the full async weighted ownership/stride protocol and exact original
timing-body inverse, plus CLI help. Its sparse screen completed with four slow
samples and a209.65ms mean, losing to both controls near193ms. It is rejected;
the dense screen was not admitted. See `head_pair_marker_sparse_closed_v1.json`.
Event reuse follows the documented
[CUDA13 lifecycle](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html),
which does not establish a performance gain.

One bounded follow-up, `small_sft_head_pair_full_marker.py`, retains the tested
provider/request/wait wrappers with an event-only14-pair ring. It records the
stage boundaries from the fast diagnostic while omitting host timestamps,
event queries and post-measurement processing. Every recurring marker remains
inside the original operation cost interval. Its two CPU cases and CLI help
passed. The sparse GPU screen completed with a200.79ms mean against controls
at193.30/192.86ms. Its175.65ms median alone does not qualify a gain; dense was
not admitted, and the marker-placement route is stopped. See
`head_pair_full_marker_sparse_closed_v1.json`.

NVIDIA documents that CUDA event timing can introduce false dependencies across
streams. The cost harness itself uses timing-enabled begin/end events, so
`small_sft_head_pair_wall_probe.py` tests that measurement hypothesis. It keeps
the original pair barrier and both full-device synchronizations, removes the
timing events and their redundant end-event fence, and records complete host
wall time. Two CPU cases plus CLI help passed, including an asynchronous180ms
completion check. Its seven-sample sparse screen passed, but the60ms slow mode
persisted. Fixed63-sample follow-ups rejected both eager and actual-SFT-like
lazy NCCL initialization with batched requests: candidate means were198.57ms
and205.18ms against fresh controls near193ms. Faster medians do not pass the
original mean-and-median gate; neither dense screen was admitted. All63 samples
and nine diagnostic blocks are retained in
`head_pair_wall_repeat63_sparse_closed_v1.json` and
`head_pair_wall_lazy63_sparse_closed_v1.json`.

`small_sft_head_pair_nsys_run.py` now prepares one bounded CUDA/NVTX timeline
with21 complete samples per case and the actual-SFT-like lazy initialization.
Its four CPU protocol, completion, inverse and command tests plus CLI help
passed. Nsight CPU sampling/context switches, CUDA event completion tracing,
memory tracking and NCCL instrumentation are disabled; no Torch profiler or
timing events are added. The original two device fences remain inside each
sample. A separate pair fence precedes rank0's capture-range close. Raw Nsight
and SQLite reports are retained under the existing component resource limits.
The capture completed all21 candidate samples in the fast mode, so it cannot
locate the unprofiled delay. Both ranks'63 sample ranges and all source,
native, memory and cleanup gates passed. The raw reports remain available in
`head_pair_nsys_closed_v1.json`; its175.84ms candidate mean is diagnostic only.
This head-transfer implementation is not promoted, and no further marker,
profiler or NCCL parameter sweep is automatically admitted.

`small_sft_async_peer_forward.py` separately tests a dependency visible in the
earlier full-model profile: receiver forward waits leave133–159ms of local
compute gaps. One serial service stream retains the exact peer receive,
compute, bank and send methods; only own MLP calls use the caller stream.
The first real layer waits for prior caller work before shared storage reuse,
and the final real layer flushes service before backward and DDP. Input and
encoded-cache tensors record their caller-stream lifetime. Source execution,
backward methods, arithmetic and cache quotas are unchanged. CPU weighted
multi-layer, retained-output and cache-lifetime tests and corrected CLI smoke
passed. The actual gate passed all945 FP32 checks, all400 replica tensors and
the original memory/ownership limits. Its fresh six-update cost screen was
slower:3.89917s versus3.72507s, a4.67% regression; the candidate is rejected
without after-control or quality evaluation. See
`async_peer_forward_actual_closed_v1.json` and
`async_peer_forward_pair_closed_v1.json`. The local profile gap was not a
guaranteed critical-path saving.

One distinct whole-model CUDA/NVTX diagnostic now uses the original cache
producer/VJP scopes with a CPU-only NVTX context manager. Its two new scope,
private-binding restoration and source-inverse tests plus CLI help passed.
`small_sft_async_peer_forward_nsys.py` retains all-six raw Nsight/SQLite reports
for one warmup and one measured update, marking scalar results diagnostic.
It adds no timing events or sample fences and enables no Torch profiler.
The retained2520-frame vendor-correlated summary shows only11.5–13.7ms of
own/peer forward MLP overlap: own forwards finish about350ms before peer
forwards on each receiver. The native benchmark then synchronizes the whole
device before backward. See `async_peer_forward_nsys_summary_v1.json`.
NCCL kernel time includes waits, and launch queue time is not evidence of GPU
idle time. No stream priority sweep is admitted.

`small_sft_peer_pipeline.py` tests a repair of that dependency. A receiver
service stream handles frozen peer forward and backward work, while own
backward runs on the original stream; final backward joins the service before
gradient averaging. Original source execution and all full VJP products remain.
Only peer wide-layer gate/up replay uses the original dense replay to avoid
the host synchronization in `nonzero()`; this extra work earns no useful FLOP
credit. The private native loop includes both forward and backward in DDP
`no_sync()`, removes the internal forward device fence, and explicitly averages
original BF16 gradients before unchanged clipping, AdamW and final fences.
Complete loop time includes every dependency; the forward phase now measures
enqueue time. All five CPU tests passed, including actual three-process BF16
averaging against native DDP and an FP64 reference. A targeted retry corrected
only a mistaken test count of native barriers and passed CLI help; the original
failure and four unchanged passing tests are retained. The delayed-peer GPU
proof passed: a hot own-backward event completed while the delayed peer-forward
event was pending, before the final service join. All18 represented-input FP32
checks passed, with maximum relative L2 of0.00499 for outputs and0.00708 for
input gradients. Small unequal lengths and a synthetic delay establish the
dependency, without performance credit. See `peer_pipeline_probe_closed_v1.json`.
A separate verification worker, whose two CPU tests and CLI passed, compares
the actual six-rank represented BF16 gradients with an FP64 mean and the
installed native DDP hook before unchanged clipping/AdamW. All945 full-model
checks, all400 state tensors per rank and the original memory limits passed;
maximum actual MLP VJP L2 error was0.01626, and actual gradient-mean per-parameter
L2 error was0.00429. Its complete six-update cost screen was slower:
3.91139s versus3.72895s, a4.89% regression. This candidate is rejected without
after-control, quality or sustained evaluation. See
`peer_pipeline_actual_closed_v1.json` and `peer_pipeline_pair_closed_v1.json`.

`small_sft_peer_batch.py` separately keeps the original compressed recipe,
native DDP, math and wait sites while submitting each source's send/receive as
one P2P batch. Receiver singleton batches preserve packet order. Three CPU
tests and CLI passed, including the complete weighted three-layer chain over
two updates with either one coalesced Work or multiple returned Work objects.
The first GPU proof failed during lazy NCCL setup with a message-size mismatch,
before numerical checks. The failure is retained. A targeted repair initializes
each pair with one symmetric barrier during warmup; its three CPU tests and CLI
passed, but the GPU retry failed with the same NCCL2.29.7 message truncation
(1024 bytes received versus512 expected) at the first grouped receive. Both
failures and source pins are retained. This route is stopped before model or
quality evaluation and has no qualified GPU semantics or performance result.

`small_sft_forward_pipeline.py` tests one compiler hint on the current streamed
global D512 primal: two pipeline stages inside the Q/K feature loop, with the
original M64/N64/R64 geometry, BF16 inputs and FP32 accumulators. The nested
recipe replaces the static parent's native efficient forward; the retained
geometry-resolved trace identifies seven streamed forward calls totaling523ms
on one source GPU. This trace is from the rejected asynchronous recipe and
does not establish a saving in the best recipe. Two CPU source/probe tests and
CLI passed. Offline compilation on SM89 and SM120 adds asynchronous copies
while retaining73984B shared memory and255 registers, with higher spill counts.
A bounded screen on physical0 and2 completed five samples of each
before-control, candidate and after-control, with byte-identical Y/LSE. The hint
was12.1–12.3% slower on SM120 and14.3% slower on SM89, with control mean drift
below0.24%. It is rejected before full FP32 or model testing; see
`forward_inner_pipeline_screen_closed_v1.json`.

`small_sft_score_activity.py` tests a separate score-packing change. The existing
delta pass writes each incoming row's exact zero/nonzero flag once, replacing
the repeated flag reduction inside every key tile. Full dP remains outside the
conditional QK replay, with unchanged P/dS equations and full dQ/dK/dV products.
The current head4/head1, query2048 schedule and BF16/F32 arithmetic stay fixed.
Four targeted CPU tests, CLI and explicit compilation of all32 retained-capture
prefix specializations passed, including final SASS evidence that full dP
precedes conditional QK on both architectures. The first CPU source-inverse
failure is retained; its helper repair passed all four cases. The complete VJP
screen passed native-gradient difference and memory checks but showed only
about0.5% improvement on SM120 and a slight regression on SM89. It does not meet
the predeclared material-cost gate and stops before full FP32 or model testing.
The bounded CPU cost readout passed, with no eligible architecture; see
`score_activity_screen_closed_v1.json` and `score_activity_CPU_closed_v1.json`.

`small_sft_sm120_heads.py` isolates an earlier comparison gap: SM120 head1 to
head4 batching while keeping query2048 fixed. Previous SM120 head2/head4 cases
also grew the query prefix. SM89 remains head4. All current kernel equations,
per-head FP32 accumulation/BF16 casts and full VJP products stay unchanged.
The first CPU attempt caught missing keyword defaults in the private function
copy. Copying the original defaults fixed the wrapper; all three tests and CLI
passed, and the failure remains retained. The completed GPU screen passed all
native-gradient, memory and ownership checks. Its roughly2% component gain
implies only14.29ms optimistic seven-call savings, below the declared37.29ms
material-cost threshold. The bounded CPU readout therefore rejects it before
FP32 or model testing; see `SM120_head4_screen_closed_v1.json`.

`small_sft_compressible_profile.py` and `small_sft_compressible_nsys.py` prepare
a fresh all-six CUDA/NVTX trace of the current quality-qualified compressed
recipe. The earlier Nsight capture used the rejected asynchronous schedule;
its local kernel costs do not establish the current best critical path. Two
new CPU cache-role/restoration and exact-recipe/command tests plus CLI passed.
The diagnostic adds only the existing cache producer/VJP CPU labels,
with no Torch profiler, timing events, copies, stream changes or added fences.
Its guarded successor retains raw Nsight/SQLite reports and all original
state/cache/source/PLE/combined-memory checks before vendor-correlated analysis.
The capture and bounded CPU analysis passed all original400-state, cache,
source, PLE and combined-memory gates. Seven streamed forward calls total
521.94ms on source2 and381.64ms on receiver0. Vendor-correlated counts, sums and
unions reproduce exactly; see `compressible_current_nsys_summary_v1.json` and
`compressible_current_kernel_geometry_v1.json`. This gives no throughput or MFU
qualification.

`small_sft_forward_ncu_probe.py` and its controller prepare hardware counters
for the unchanged original primal. Two CPU native-call/NVTX-command tests and
CLI passed. The bounded attempt failed on physical0 with `ERR_NVGPUCTRPERM`;
the driver denied performance-counter access. Original finite/warm-byte Y/LSE
and memory checks passed, with outputs retained. No hardware metrics were
collected, physical2 was not run, and no driver or service configuration changed.
See `forward_NCU_permission_failure_v1.json`.

`small_sft_probability_support.py` completed a CPU-only FP64 distribution check
of64 late query/head rows from the original capture. A compact top256 cache
failed its declared feasibility screen:99% probability mass required1685–20995
keys, and1% probability L2 error required166–5815. No truncation, cache or model
implementation is introduced. `small_sft_row_balance_bound.py` completed a local
non-NCCL/MLP union-based linear service model, selecting one uniform15360-row
split. The first attempt's source-validation rejection is retained; the corrected
CPU analysis passed. Its modeled139ms compute reduction excludes communication,
shape, cache and allocation effects and does not establish a measured speedup.

`small_sft_uniform_rows.py` changes only the private peer partition from12288 to
15360, retaining the current compressed/selective recipe. Three CPU tests and
CLI passed, including weighted forward/VJP transport on actual-size partitions.
The model check passed900 original same-input FP32 dX cases over10.37billion
coordinates, all400 finite, rank-identical state tensors, cache/source/PLE and
original combined30/23GiB memory limits; see `uniform_rows_actual_closed_v1.json`.
The completed six-update timing files show3.82491seconds/update versus a fresh
3.73450-second control, about2.42% slower. The formal CPU integrity/cost readout
passed all state, memory and provenance checks and confirmed both mean and
median regressions; see `uniform_rows_pair_closed_v1.json`. This candidate stops
before further controls, quality or sustained evaluation; the qualified best
remains61.88293%.

`small_sft_qk_replay_half.py` isolates short FP16 partials only in excluded
backward QK reconstruction. The useful primal and full dP/dQ/dK/dV products keep
BF16/F32, with unchanged external FP32 score state, per-head casts and schedule.
Three source/ownership regressions, CLI and all32 actual full/ragged-prefix
compile proofs passed, showing full BF16/F32 dP before conditional FP16 QK in
final machine code. The first dense complete-VJP screen passed native-gradient
and memory checks but was0.20–0.41% slower on SM120 and0.80–1.23% slower on SM89;
its cost readout rejects both architectures. See `qk_replay_half_dense_closed_v1.json`.
Final instructions also exposed lost QK unrolling and extra conversion work.
One explicit-unrolling correction retains the same arithmetic. Its first
compile caught a runtime/constexpr loop-variable conflict; giving the QK loop
its own induction variable fixed it. All three tests, CLI and32 compiled cases
then passed, each with256 unrolled FP16 QK instructions and full useful dP.
The corrected dense screen passed native-gradient and memory checks but was
24–27% slower. Its completed cost readout rejects both architectures; see
`qk_replay_half_dense_closed_v3.json`. This route stops before sparse-input,
original FP32, model and quality evaluation and has no MFU qualification.

`small_sft_query_resident_forward.py` loads each full BF16 query tile before the
key loop and retains the original online attention equations and full512-wide
BF16/F32 products. One source-inverse regression passed. Its M64/N32 launch
compiled to102400 shared bytes, exceeding the unchanged101376-byte limit on
both architectures. A single N16 fit correction uses83968 bytes, with no
increased stack/spills against the original control and no spills on SM120;
both reassembled binaries match the actual compiler output. The separate ABI
regression and both probe/controller CLI checks pass. Its seven-sample original
full-length GPU bracket completed about2.2 times slower on both architectures,
so it stops before FP32 or model testing. The original native absolute-error
screen also failed; this does not establish failure against the separate FP32
reference. See `query_resident_fit_GPU_closed_v1.json`.

`small_sft_source_chunks.py` tested16384-row source MLP chunks against the
current2048/8192 policy, including the actual narrow INT8 producer/cache and
all three full BF16/F32 VJP products. Three CPU regressions and CLI passed.
Both widths passed the original represented-input FP32 forward/gradient caps,
full19924-row product coverage and cache-drain checks. The weighted15-narrow,
20-wide service estimate showed no material gain against the timing bracket;
the candidate stops before full-model admission. See
`source_chunks_operation_closed_v1.json`; the estimate is not update MFU.

`small_sft_gluon_query.py` makes the MMA layouts explicit for one M32/N64
primal, staging four128-feature QK/PV fragments within the same CTA. Compiled
MMA work per query row matches the original full512-wide products. Keeping all
query fragments as register operands increased spills and failed the CPU
resource gate. `small_sft_gluon_shared_query.py` instead retains those fragments
in49,152-byte shared storage, passing both launch regressions, both CLI checks
and the two-target compile gate with fewer spills than the controls. The
retained32K GPU bracket produced byte-identical native Y/LSE, but ran about28%
slower on SM120 and20% slower on SM89. This route stops before FP32, model or
quality evaluation; see `gluon_shared_query_GPU_closed_v1.json`.

`small_sft_compressed_mlp_scratch.py` adds five owned losslessly compressed
BF16 scratch stores to the selected R12288 recipe. All three full dense MLP
VJP products remain; gate/up replay, precision, masks, global weighting and
optimizer are unchanged. The actual-model check passed945 FP32 gradient
comparisons across10,366,540,800 coordinates, all400 finite byte-equal state
tensors on six ranks, and the original combined30/23GiB memory limits.

The six-update bracket measured3.677683s/update against3.719870 before and
3.740059 after; mean and median gains exceed1% and the control drift. This is
about62.65% useful MFU. Matched17 runs on seeds7/11 measured3.667746/3.672781s
and passed the original44-example,23-repository,2850-target-token HF-SDPA
quality check. Their10000-draw repository bootstrap upper95 delta-NLL bounds
were+.00477277/+.00580832, within the unchanged+.01 margin. See
`compressed_MLP_scratch_two_seed_quality_closed_v1.json`. This qualifies short
performance and held-out NLL only. Sustained best remains50.72186%; a new
600-second result, whole-job time/energy improvement and70% are unproven.

The new recipe's CUDA/NVTX timeline retains all six400-tensor replicas and
original cache, memory and cleanup checks. Source2 MLP backward activity fell
from534.88 to471.16ms; receiver0 own backward fell from542.73 to485.84ms.
Global primal remains521.55/381.12ms respectively. Local activity totals and
NCCL waits are not additive critical-path savings. See
`compressed_MLP_scratch_kernel_geometry_v1.json`; the final geometry wrapper
failure and its read-only completion receipt are preserved.

`small_sft_compressed_pool.py` supplies a private Torch MemPool backed by
verified lossless CUDA compression. Both architectures passed all65536 BF16
bit patterns, F32 payloads, views, cross-stream lifetimes, pool-handle deletion
and zero-leak accounting. The default caller scope misses backward workers.
With documented caller-thread backward, repeated independent engine sums,
nonreentrant checkpoint replay and exception restoration passed on both cards;
see `compressed_pool_capability_closed_v2.json` and
`compressed_pool_backward_coverage_closed_v1.json`.

The controlled retained-operand add screen was byte-identical to native.
Sparse additions saved78–81%; dense additions were unchanged and mixed inputs
improved only on SM89. These component timings have no layer-count or MFU
projection; see `compressed_pool_add_cost_closed_v1.json`. The backward-only
model wrapper passed three CPU regressions and the complete no-CUDA worker
CLI. Its separate actual-update diagnostic must retain the original combined
memory,945 FP32 and400-state replica gates before any timing promotion.
The first attempt failed on all three source ranks during the first backward:
external scratch reported CUDA allocation failure while the private pool held
about3GiB with zero rejections. Its partial inventories and verified early
teardown are retained in `compressed_pool_actual_failed_v1.json`. A successor
releases inactive native forward cache before backward and drops each phase
pool handle afterward; surviving tensors retain their mappings. Both release
costs remain in backward timing, and the4GiB pool and23/30GiB combined caps
are unchanged. That successor also failed during its first warmup backward.
Source allocation warnings preceded private-pool OOMs on all six ranks;
cleanup inventory assertions prevented complete final accounting. No update
completed. See `compressed_pool_actual_failed_v2.json`; this route stops before
model timing without widening the original limits.

The retained trace audit assigns89.63ms of source2's123.44ms full-hidden BF16
addition activity to the backward worker, and52.55ms of receiver0's72.27ms.
Exact grids,128-thread blocks, counts and clipped durations reconcile to the
original geometry. Both earlier parser failures remain preserved. This is a
local activity budget, not a critical-path saving; see
`hidden_add_launch_phase_audit_v3.json`.

`small_sft_native_add_observer.py` tests native operation callbacks while
preserving engine storage reuse. The first build mismatched Torch's release
ABI; the corrected CPU proof preserves both stealable and retained branch sums,
exact addition counts, filtering, native exception unwinding and callback
removal. `small_sft_native_add_pool.py` then builds a selective out-of-place
BF16-add allocator scope using the existing pool's thread-filtered native API.
Its CPU build, source inverse, configuration guards and CPU-device exclusion
pass without initializing CUDA. Both architectures subsequently pass native
backward-worker coverage, all65536 BF16 patterns through native addition,
checkpoint replay, native exception cleanup and cross-stream early-release/
reuse checks, with4MiB private peaks and zero final live mappings. See
`native_add_pool_capability_closed_v1.json`. This provides no model timing or
MFU evidence. `small_sft_native_add_cost_probe.py` retains the original native-add
arithmetic and tests output allocation with native inputs and one compressed
carry input separately; callback costs stay in the timing bracket. Its CPU
entry/source-inverse checks pass. The first completed cost bracket preserves
native bytes and FP32 caps, but its dense/sparse left-compressed comparisons
also changed operand aliasing: controls read one tensor twice, while the
candidate reads separate copies. Those combined effects cannot qualify a
placement-only gain. See `native_add_cost_alias_audit_v1.json`.
`small_sft_native_add_distinct_probe.py` corrects that control with separate
left/right buffers on both sides of the comparison; the original arithmetic,
sample counts, memory and numerical gates remain fixed.
The corrected four brackets pass native bytes, FP32 and cleanup gates. Sparse
additions improve about37% on SM120 and35–67% on SM89 depending on input
placement; dense/mixed cases stay within1%. See
`native_add_distinct_closed_v1.json`. This remains a primitive result.

The first selective model check completes its warmup backward with about0.4GiB
private storage and zero allocator OOM/retry, but the callback error gate stops
all ranks before Adam. CPU reproduction confirms that the existing warmup FLOP
observer nests native addition records; ordinary execution has depth1.
`small_sft_native_add_model_warm.py` leaves that original instrumented warmup on
native allocation, then selects output storage only for uninstrumented measured
backward. Eleven CPU regressions and its complete CLI pass. Pool setup remains
inside the first measured update, with unchanged zero-error and original
numerical/memory gates. The retry completes native warmup and measured backward,
but exactly42 callback errors per rank stop it before the measured Adam step;
allocator OOM/retry/backend counters stay zero. See
`native_add_actual_failed_v2.json`. The original attention cache also keeps two
dispatch modes active during replay. New bounded CPU tests isolate that path
and compare a native primitive filter that skips Python-wrapper records while
preserving the allocator's strict concurrency/API-error guard. The CPU view
cases stay at depth1, except the separately recorded vmap case at depth4.
The first replay diagnostic incorrectly counted only replay additions and
failed its total-count assertion; its dependent build stopped before setup.
The corrected replay proof measures55 native additions versus97 records with
the cache modes, exactly42 extra records at depth3. Primitive filtering keeps55
at depth1 in both cases, with exact gradients and all seven cache entries
consumed. A sequenced gate fixes the missing-prerequisite admission race.
After correcting a CLI source marker, both GPU architectures pass the original
native-worker/raw-BF16/exception/checkpoint/cross-stream checks plus both cache
modes, with4MiB private peaks and zero errors or final mappings. See
`native_add_primitive_capability_closed_v1.json`. The retried model completes a
genuine update with140 selected/closed additions and zero callback errors on
every rank; all final private mappings are released. Its CPU readout passes
the400 finite, identical replica states, source/cache/PLE/eight-store and memory
gates. The945 FP32 checks are warmup evidence: this version deliberately leaves
the pool inactive during warmup. Reduced-gradient hashes differ from warmup and
the retained control; that alone does not establish an error. See
`native_add_actual_execution_phase_audit_v3.json`.
Before timing, a new bounded diagnostic uses the existing original worker with
the pool active during both warmup and measurement. The primitive filter now
supports those observer modes, so the workaround is unnecessary. This lets the
same945 FP32 checks exercise candidate allocations, with both backward phases
subject to the original error and combined memory caps. This check passes all945
same-input FP32 checks with the pool active, all400 finite replica states,
exactly-once caches, eight stores, both phase memory caps and final cleanup.
See `native_add_actual_closed_v4.json`. A fresh six-update control passes at
3.66644 seconds/update. The allocator candidate takes3.68668 seconds and is
0.55% slower by mean and0.11% slower by median. The strict paired readout passes
the original integrity gates and fails the prospective improvement gate. This
version stops before after-control, longer training, quality or sustained runs;
see `native_add_pair_closed_v1.json`.

`small_sft_receiver_heads.py` separately tests four local heads per VJP batch
on SM120, retaining SM89's four heads, query2048, all gradient products,
per-head casts and compressed stores. Five CPU ownership/source/closure tests
pass. Its isolated retained-input screen passes native-difference and combined
memory checks, but dense VJP time regresses1.47% against both controls; sparse
time improves3.16%. The source-pinned readout rejects promotion to the model;
see `receiver_heads_closed_v1.json`.

`small_sft_query4096.py` tests a different tradeoff: query4096 with two source
heads and one receiver head. It halves the number of FP32 prefix updates while
adding5.879% padded dense work on the retained32212-token capture. Five CPU
factory/source/product/coverage checks pass. The four-case component passes
native-difference and12GiB combined-memory checks, but raw VJP timing regresses
3.56–7.26% across both architectures and dense/sparse inputs. The strict readout
verifies450 source archives and all four failures of the benefit gate; no model
or FP32 evaluation is admitted. See `query4096_closed_v1.json`.

`small_sft_gluon_shared_n32.py` prepares one offline resource hypothesis with
shared M64 queries, N32 key tiles and QK4x2/PV1x8 warps. Retained IR and PTX
place shared-query loads inside the key loop, so this experiment does not rely
on a hoisting claim. Smaller operands may reduce register replication, at the
cost of twice as many online-softmax steps. Its first CPU attempt stops on an
ambiguous source marker before compilation; the corrected marker addresses
only key/value rows. Both offline targets then pass at254 registers, zero
stack/spills and72KiB shared memory, separately counting64 QK plus64 PV MMA sites
per32 keys. This excludes the duplicated QK work found in the earlier full-query
N32 implementation. Two launch tests and both CLI checks pass. The GPU screen
passes native-difference, actual-JIT resource and memory checks, with raw gains
of about1% on SM89 and3.7% on SM120. A seven-call projection is only5–14ms, below
the original37.3ms benefit floor; this is not measured model savings. The strict
CPU closure verifies122 source archives, both actual CUBINs match the offline
binaries, and neither device passes the benefit gate. See
`gluon_shared_n32_GPU_closed_v1.json`, `gluon_shared_n32_CPU_closed_v2.json` and
`gluon_n32_cost_attribution_limits_v1.json`.

`small_sft_gluon_shared_key_first.py` preserves M64N64 equations but stages each
key fragment before its query operand. Both compile and preserve full matrix
work, but spill/stack caps still fail; it stops before GPU timing. The distinct
`small_sft_gluon_two_blocks.py` keeps full D512 and QK once, using M32N32W4 to
test conditional capacity for two independent blocks. Both targets compile
within the original spill/shared-memory caps, but a postcompile audit rejects
the legal one-dimensional PTX `.reqntid 128` spelling. The corrected parser
preserves directive identity and exact dimensions; its queued audit reuses the
unchanged CUBIN/PTX and launch-test evidence, with eight parser regressions.
GPU admission still requires the completed resource/work audit, including2048
warp MMA instructions per64-query/64-key region. Capacity alone does not prove
occupancy or speed.

`small_sft_dq_lt.py` prepares an independent dQ-only GEMM comparator with the
current full-VJP schedule and optional compressed scratch. It restores the
process-wide BLAS preference on every exit and is restricted to a standalone
single-worker component; it is not admitted for the concurrent training worker.
All seven CPU factory/restoration checks pass using the established isolated
pytest runner; the first missing-pytest harness failure is retained. A conditional work calculation
matches168 profile calls to twelve full2048-query prefixes per head group and
global layer. If that attribution is correct, the family is already near the
nominal BF16/F32 reference peak. This is not a hardware ceiling or a confirmed
operation mapping; see `attention_dQ_conditional_work_bound_v1.json`.

`small_sft_gluon_native_pv.py` tests the native QK2x4/PV1x8 warp layouts with
native streamed64-feature QK and four PV128 fragments. Its two launch checks
and both no-CUDA compilations passed, with the full BF16/F32 work ledger.
Both targets exceeded the original spill/stack caps, so this version stops
before GPU evaluation; see `gluon_native_PV_CPU_closed_v1.json`.

`small_sft_gluon_shared_native_pv.py` combines shared M32 queries with the native
PV layout. Both CPU launch/resource gates pass and the full32K GPU bracket is
byte-identical to native Y/LSE, but costs about17% more on SM120 and23% more on
SM89. The unchanged event/wall cost gates reject both; see
`gluon_shared_native_PV_GPU_closed_v1.json`. One native64-row combination tests
the doubled-CTA hypothesis with the same shared Q and corrected PV layout.
It compiles the full256 MMA sites but exceeds both original spill/stack limits,
so receives no GPU run; see `gluon_shared_native_rows_CPU_closed_v1.json`.

`small_sft_flashinfer_forward.py` adapts the pinned installed FlashInfer
FA2 D512 primal, preserving BF16 Q/K/V/output, F32 accumulation, causal scale1,
shared K/V strides and natural-log LSE for the unchanged backward. Four CPU
adapter checks and both probe/controller CLIs passed. The stock single-prefill
path uses a512-byte addressable accumulator frame and repeats QK across two
output halves; its original resource gate failed, so it received no GPU run.

`small_sft_flashinfer_single_vo.py` privately enables the existing BF16 VO-split
helpers for single requests with two paired guards. Three regressions verify
unchanged helper bodies, inverse source mapping and stale-guard rejection.
The installed package remains intact. After a retained missing-relative-include
failure, the corrected private build passed both targets: registers236/250,
zero stack/local storage and conservative total shared-memory bounds70144/
71168 bytes, within the original limits. The full32212-token seven-sample
before/candidate/after bracket nevertheless measured about15% slower on SM120
and13% slower on SM89. This route stops before full FP32, model or quality
qualification. Raw results and strict cost readout are retained under
`flashinfer-single-VO-GPU-v1/` and `flashinfer_single_VO_GPU_closed_v1.json`.
Compiler resources alone do not establish throughput.

The user-authorized checkpoint cleanup removed48 adapter/Adam binaries from
eight completed rejected candidate/verification cohorts, totaling1,544,641,920
logical bytes. Six guard regressions passed before the exact SHA256 deletion
plan; all48 paths are absent and their metadata JSON remains. Measurement
records, controls, promoted states and base models remain available. The
deletion manifest and incremental receipt are under
`checkpoint-cleanup-CPU-v1/plan/` and `checkpoint-delete-v1/`.

`small_sft_sparse_wire.py` is a storage-only backward-packet prototype carrying
up to64 raw BF16 rows, indices and every negative-zero bit. Nine CPU regressions
and the actual47-row incoming tail pass exact bit checks. GPU byte/guard tests
also pass on SM89/SM120, including all65536 BF16 patterns and stale/overflow/
invalid-index cases. The packet is2556432 bytes versus37748736 dense bytes.
The isolated three-pair,20-exchange transport bracket includes a global guard
before a hypothetical Adam step and saves34.53–34.57ms, below the prospective
37.289ms integration floor; see `sparse_wire_transport_closed_v1.json`. This
version stops before model integration. The probe echoes bytes and executes no
MLP VJP, so it receives no useful-FLOP or MFU credit. Future model integration
must retain all three full native BF16/F32 VJP products and check every packet
guard globally before Adam. No training-quality evidence is claimed.

The bounded query/head schedules and shared-K/V gradient screens passed all
full-length FP32 forward/gradient gates on both architectures. New query/head
schedules showed no material SM89 gain and were slower on SM120. Shared-K/V
accumulation showed no material SM89 gain and about 4.4% component improvement
on SM120; training integration is deferred until a new profile demonstrates
that it would improve the critical path. See `attention_screens_closed_v1.json`.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python benchmarks/.venv/bin/python --with pytest \
  python -m pytest -q \
    benchmarks/training_perf/test_small_sft_prefix_forward.py \
    benchmarks/training_perf/test_small_sft_mlp_layout_probe.py \
    benchmarks/training_perf/test_small_sft_frozen_embeddings.py \
    benchmarks/training_perf/test_small_sft_bf16_reduction_probe.py \
    benchmarks/training_perf/test_small_sft_half_recompute_probe.py \
    benchmarks/training_perf/test_small_sft_norm_rope.py \
    benchmarks/training_perf/test_small_sft_attention_schedule.py \
    benchmarks/training_perf/test_small_sft_shared_kv_attention.py \
    benchmarks/training_perf/test_small_sft_forward_resources.py \
    benchmarks/training_perf/test_small_sft_paired_recompute_probe.py \
    benchmarks/training_perf/test_small_sft_cached_mlp.py \
    benchmarks/training_perf/test_small_sft_offload_mlp_probe.py \
    benchmarks/training_perf/test_small_sft_forward_candidate.py \
    benchmarks/training_perf/test_small_sft_forward_width.py \
    benchmarks/training_perf/test_small_sft_int8_cache_probe.py \
    benchmarks/training_perf/test_small_sft_int8_cache.py \
    benchmarks/training_perf/test_small_sft_forward_cache.py \
    benchmarks/training_perf/test_small_sft_forward_cache_16k.py \
    benchmarks/training_perf/test_small_sft_mlp_density.py \
    benchmarks/training_perf/test_small_sft_zero_reconstruction.py \
    benchmarks/training_perf/test_small_sft_zero_reconstruction_binding.py \
    benchmarks/training_perf/test_small_sft_zero_reconstruction_profile.py \
    benchmarks/training_perf/test_small_sft_zero_reconstruction_seed11.py \
    benchmarks/training_perf/test_small_sft_sparse_global_capture.py \
    benchmarks/training_perf/test_small_sft_sparse_score.py \
    benchmarks/training_perf/test_small_sft_sparse_score_run.py \
    benchmarks/training_perf/test_small_sft_sparse_score_seed11.py \
    benchmarks/training_perf/test_small_sft_shape_profile.py \
    benchmarks/training_perf/test_small_sft_local_gqa.py \
    benchmarks/training_perf/test_small_sft_local_capture.py \
    benchmarks/training_perf/test_small_sft_unbind_inputs.py \
    benchmarks/training_perf/test_small_sft_unbind_16k.py \
    benchmarks/training_perf/test_small_sft_unbind_10k.py \
    benchmarks/training_perf/test_small_sft_unbind_profile.py \
    benchmarks/training_perf/test_small_sft_selective_schedule.py \
    benchmarks/training_perf/test_small_sft_selective_schedule_workers.py \
    benchmarks/training_perf/test_small_sft_alias_zero.py \
    benchmarks/training_perf/test_small_sft_layer_rows.py \
    benchmarks/training_perf/test_small_sft_forward_state.py \
    benchmarks/training_perf/test_small_sft_gradient_layout.py \
    benchmarks/training_perf/test_small_sft_compressible_binding.py \
    benchmarks/training_perf/test_small_sft_compressible_seed11.py \
    benchmarks/training_perf/test_small_sft_partial_heads.py \
    benchmarks/training_perf/test_small_sft_head_pair.py \
    benchmarks/training_perf/test_small_sft_head_pair_batched.py \
    benchmarks/training_perf/test_small_sft_head_pair_profile.py \
    benchmarks/training_perf/test_small_sft_head_pair_timeline.py \
    benchmarks/training_perf/test_small_sft_head_pair_gc_probe.py \
    benchmarks/training_perf/test_small_sft_head_pair_gc_v2_probe.py \
    benchmarks/training_perf/test_small_sft_head_pair_stage_timing.py \
    benchmarks/training_perf/test_small_sft_head_pair_host_timing.py \
    benchmarks/training_perf/test_small_sft_head_pair_marker.py \
    benchmarks/training_perf/test_small_sft_head_pair_full_marker.py \
    benchmarks/training_perf/test_small_sft_head_pair_wall_probe.py \
    benchmarks/training_perf/test_small_sft_head_pair_wall_repeat_probe.py \
    benchmarks/training_perf/test_small_sft_head_pair_wall_lazy_probe.py \
    benchmarks/training_perf/test_small_sft_head_pair_nsys.py \
    benchmarks/training_perf/test_small_sft_async_peer_forward.py \
    benchmarks/training_perf/test_small_sft_async_peer_forward_profile.py \
    benchmarks/training_perf/test_small_sft_peer_pipeline.py \
    benchmarks/training_perf/test_small_sft_peer_pipeline_verify.py \
    benchmarks/training_perf/test_small_sft_peer_batch.py \
    benchmarks/training_perf/test_small_sft_forward_pipeline.py \
    benchmarks/training_perf/test_small_sft_score_activity.py \
    benchmarks/training_perf/test_small_sft_qk_replay_half.py \
    benchmarks/training_perf/test_small_sft_query_resident_forward.py \
    benchmarks/training_perf/test_small_sft_query_resident_fit.py \
    benchmarks/training_perf/test_small_sft_sparse_wire.py \
    benchmarks/training_perf/test_small_sft_uniform_rows.py \
    benchmarks/training_perf/test_small_sft_sm120_heads.py \
    benchmarks/training_perf/test_small_sft_compressible_profile.py \
    benchmarks/training_perf/test_small_sft_forward_ncu.py \
    benchmarks/training_perf/test_small_sft_forward_gqa_rows.py
```
