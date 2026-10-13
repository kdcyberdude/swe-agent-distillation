# Resident E2B natural32K SFT

`small_sft_run.py` runs the existing `sft.py` fixed-update loop on physical
GPUs0–5. It preserves the six natural documents, rank32 q/v LoRA, BF16 settings,
assistant target masks, loss, warmup reset, gradient checks/clipping, seed and
continuous AdamW updates. Both recipes use the already maintained resident
frozen-MLP1024 chunk checkpoint binding.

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

## Local prerequisites and scope

The local model directory `models/gemma-4-E2B-it/` and admitted input fixture
`benchmarks/training_perf/research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json`
are required. Models and admitted data intentionally remain ignored, following
the existing benchmark convention. The fixture SHA256 must be
`0c50d3602c63a73c8cca7c553625e6e307a3e71f2c24b6c14e5571e1b87d6fac`;
its six document lengths are 32140, 32101, 32212, 32142, 32078 and 32157.

The hybrid recipe supports this fixed unpadded single-document causal512 mask,
BF16 local8:1 attention with D256, scale1 and zero dropout. It is experimental,
not an arbitrary-mask attention implementation. Other workloads keep using
their existing entrypoints. Inputs and verifier internals are never added to
the acting model's context.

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
  --output /alex/gemma-swe-training-perf/sft_mfu_20261013/UNIQUE_LABEL \
  --candidate hybrid --attention-cache --repeats 3
```

For the resident baseline, omit the candidate and cache options. `--profile`
profiles the first measured update on rank2 by default and makes timing
diagnostic. Each rank retains source checksums and a completion receipt with
attention/cache counters, alongside the original loop's gradient and Adam state.

## Qualification and CPU checks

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
    benchmarks/training_perf/test_small_sft_run.py \
    benchmarks/training_perf/test_small_sft_readout.py
```

CPU ATen test kernels validate dispatch/autograd structure, not CUDA attention
arithmetic or performance. Historical snapshots and receipts remain local and
intact; the maintained wrapper imports no ignored experiment runtime beyond the
already allowlisted MLP dependency.
