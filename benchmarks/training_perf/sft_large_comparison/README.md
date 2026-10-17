# Large SFT hardware baseline comparison

This comparison uses the existing Gemma4 31B QAT W4A16 compressed-tensors
checkpoint in both arms. The copied official Unsloth Kaggle SFT notebook and
license are pinned under `/alex/gemma_swe_artifacts/sft_large_comparison_20261015/upstream`.
The Unsloth arm adapts its loader and LoRA training to the current native SFT
recipe; it is a separate cohort from the literal NF4/rank8/FineTome notebook.

Both arms retain the same six admitted Open-SWE documents (32140,32101,32212,
32142,32078,32157 actual tokens), exact token IDs and final-assistant masks,
2027 supervised targets, global token-mean CE, initialized BF16 q/v rank32,
alpha64, AdamW at1e-5 with original defaults and clipping at1.0. One reset
warmup precedes900 continuous wall-clock seconds, including communication,
rank waits and optimizer work. Physical GPUs0–5 are exclusively reserved;
GPU6 and unrelated workers are excluded.

The Unsloth arm keeps packed INT4 checkpoint values without NF4 conversion,
with ten decoder layers on each card. Its default32K attention attempted a
123.14GiB score allocation and is retained as a failed control. The adapted
baseline explicitly expands GQA, aligns mask storage and uses FP32 efficient
SDPA in eight-head groups with BF16 layer interfaces. BF16 efficient attention
failed the fixed FP64 gK/gV outlier screen; the FP32 replacement passed on all
six devices using retained actual operands/incoming gradients. Each measured
run also screens real forward outputs and all three input gradients of sampled
local/global attention sub-operations before measurement. The source snapshots
retain the unchanged numerical policy and every failure. The optimized arm preserves the
existing opt-in QKV/global-preferred saved-layer FSDP implementation.
Record installed versions and actual placement. Hardware performance does
not establish numerical identity or convergence: the optimized path's
retained five-update gradient-norm trajectory failure stays separate from
its operation checks and bounded held-out evidence.

MFU is the same algorithmic useful-matrix estimate in both arms, divided by
all six cards'1124.1TFLOP/s dense BF16 reference. It excludes padding, replay,
frozen-weight gradients and scalar operations. Point curves distribute
useful work uniformly inside observed intervals; conservative containment
and intersection bounds remain in every minute and whole-window readout.
DRAM and PCIe use finalized CUPTI byte ledgers, with at least99% coverage
on every card in every minute. Mean GPU-board power uses cumulative NVML
energy over the same window, with energy boundary witnesses retained.
CPU/RAM/PSU energy is outside this board-power measurement.
Collectors close just after the common900-second endpoint even if the final
optimizer update takes longer. Closing that update and exporting state still
count in whole-job time. Initialization, compilation and one reset warmup are
outside the900-second hardware interval and remain recorded separately.

All plans, retained failures, sources, traces, checkpoints, JSON/CSV averages
and PNG curves live under `/alex/gemma_swe_artifacts/sft_large_comparison_20261015`.
The repository results link points there. Launch through `gpu_queue.py`;
the prepared manifests pin the source and bounded resource decision.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -B -m pytest -q benchmarks/training_perf/test_sft_large_comparison.py
uv run --no-project --python benchmarks/.venv/bin/python python -B benchmarks/training_perf/sft_large_comparison/readout.py JOB --arm optimized --output REPORT.json
uv run --no-project --python benchmarks/.venv/bin/python --with matplotlib python -B benchmarks/training_perf/sft_large_comparison/plot.py OPTIMIZED.json UNSLOTH.json --output COMPARISON_DIRECTORY
```
