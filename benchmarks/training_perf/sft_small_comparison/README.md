# Matched E2B natural32K SFT hardware baseline

The user-authorized comparison runs each arm for900 continuous post-warmup
seconds on exclusive physical GPUs0–5. GPU6 stays excluded. Both arms use the
existing BF16 `models/gemma-4-E2B-it` checkpoint, the exact six admitted
near32K Open-SWE documents and response masks, global batch6 with one document
per DDP worker, rank32/alpha64 q/v LoRA, and the exact native initial adapters.
The shared objective is response-token mean CE with the original softcapped
chunk128 head; AdamW uses LR1e-5, default weight decay.01/betas, BF16 state,
FP64 gradient norm and clip1. Each arm completes a full-length warmup and
resets adapters/Adam before measurement. Setup/export stay in whole-job timing.

The optimized arm calls maintained `small_sft_run.py --candidate bmm
--attention-cache`. Private reversible source seams change only duration,
counter rendezvous and observations. Its local FlashAttention, global BMM
backward/cache7, RMSNorm and resident MLP1024 arithmetic remain unchanged.
Prior operation and17-update held-out NLL pilot evidence is documented in
`../small_sft_README.md`; this hardware comparison does not prove convergence.

The official E2B text SFT notebook and license were copied to the study's
`upstream/` before adaptation. The Unsloth arm retains its BF16 FastModel loader,
PEFT LoRA installation and gradient checkpointing, adapted to the shared32K,
rank32, q/v-only, six-DDP-worker native training contract. It uses the identical
native selected-response head function. A bounded stock-attention two-update
screen precedes the900s run. Any required compatibility changes and failures
remain explicit, with prospective actual-input forward/all-input-gradient
precision checks before sustained measurement. This cohort differs from the
literal notebook's FineTome/rank8 recipe.

The stock full32K screen failed when SDPA requested an additional30.8GiB
attention allocation. The admitted adaptation uses standard GQA expansion,
value-preserving aligned masks and FP32 efficient SDPA in eight-head groups,
with BF16 model/adapter interfaces. Each DDP worker sees only its assigned
physical card, preventing unused cross-device CUDA contexts. All12 actual-input
FP64 attention screens passed across six cards and both D256/D512 geometries;
the matched warmup-loss gates and two measured Adam updates passed as well.
Full-model quality equivalence remains unqualified. Raw failed stock attempts
and the prospective unchanged numerical thresholds remain in the study archive.
The separate retained-input paired control also compared stock BF16 SDPA and
the admitted FP32 path with the same FP64 reference on all12 samples. The FP32
path passed all12; stock BF16 failed the unchanged sampled-gradient policy.

Unsloth measurement v1 completed900s but failed collector finalization on GPU1:
CUPTI changed the CPU timestamp mapping of already-discarded startup guard0.
The retry uses the retained collector-v3, which excludes only that discarded
guard from timestamp requery. Every contributing sample still requires exact
timestamp/metric/image checks; no overlap or rounding tolerance was added.
The learner now exports final adapters/Adam before requesting counter shutdown,
so a telemetry failure also preserves the completed learner state. Failed
receipts remain failed. These instrumentation changes preserve training math.

`controller.py` and the existing isolated Unsloth controller inherit queue
leases and use bounded resources. CUPTI measures DRAM read/write and PCIe bytes
on all six devices; strict finalization and at least99% coverage in each of
15 minute windows are required. Mean power is cumulative NVML board energy
over the same900 seconds; CPU/RAM/PSU energy is outside scope. Whole-job timing,
raw sampled power, counters/images, source pins and adapter/Adam states remain.

MFU is an algorithmic useful-matrix estimate against the six cards' dense BF16
1124.1TFLOP/s reference. It excludes replay/padding and unnecessary frozen
gradients. Completed whole-update intervals include communication/waits.
Curves retain a uniform work-apportionment point estimate plus conservative
contained/intersecting update bounds. GPU busy and memory busy are not MFU or
bandwidth measurements. Matched losses/initial hashes do not establish equal
gradients, convergence or task quality across libraries.

All generated artifacts live at
`/alex/gemma_swe_artifacts/sft_small_comparison_20261015/`.
The optimized900s run `sft-small-optimized-32k-r32-900s-v3` closed successfully;
its final readout is `optimized-900s-measurement-v2.json`. The earlier v1 completed
the training window but failed during post-training summary generation; it
stays failed, with a separate unaccepted hardware audit. The private duration
wrapper now supplies the actual completed update count to the original summary.
`readout.py` rejects failed/short jobs, mismatched initial tensors/data,
incomplete Adam updates, missing byte coverage and failed counter close.
`plot.py` exports comparative JSON/CSV, per-GPU averages and minute rows, plus
scientific comparison and per-device PNG curves. Failed attempts stay intact.

Both accepted runs are complete. Unsloth job
`sft-small-unsloth-compatible-32k-r32-900s-v2` passed all six collector closes;
its report is `unsloth-900s-measurement-v1.json`. The accepted export is
`comparison-v2/`: averages JSON/CSV,12 GPU-average rows,180 GPU-minute rows and
three PNG figures. `comparison-v1/` is an incomplete export retained after a
missing plotting dependency; it is not the accepted comparison.

| Arm | Estimated MFU | DRAM GB/s, six-card sum | Mean six-board watts | Input tokens/s, estimate |
| --- | ---: | ---: | ---: | ---: |
| Unsloth compatible |11.76315%|2741.968|2445.788|9843.784|
| Optimized BMM/cache7 |33.55105%|2730.059|2735.629|28076.613|

The optimized arm delivers2.8522× input throughput with1.1185× mean board power.
These are two fixed900s hardware windows, not measurements to equivalent quality.
Whole-worker energy uses each board's own first/last cumulative readings, with
exact endpoints retained. Those endpoints differ across boards and remain
separate from the exact common900s training interval; no shutdown-gap energy
interpolation is used.

Recreate figures from the closed reports with the cached plotting dependency:

```sh
MPLCONFIGDIR=/alex/gemma_swe_artifacts/sft_small_comparison_20261015/plot-cache \
uv run --offline --no-project --python benchmarks/.venv/bin/python --with matplotlib \
python -B benchmarks/training_perf/sft_small_comparison/plot.py \
  /alex/gemma_swe_artifacts/sft_small_comparison_20261015/optimized-900s-measurement-v2.json \
  /alex/gemma_swe_artifacts/sft_small_comparison_20261015/unsloth-900s-measurement-v1.json \
  --output /alex/gemma_swe_artifacts/sft_small_comparison_20261015/UNIQUE_EXPORT
```

CPU checks:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --offline --no-project --python benchmarks/.venv/bin/python --with pytest \
python -B -m pytest -q -p no:cacheprovider \
  benchmarks/training_perf/test_sft_small_comparison.py
```
