# Short-context QAT FSDP2 backward probe

## Status

Implemented in `adapters/qat_backward_probe.py` on 2026-09-28. **No full-model
GPU execution was performed by this task.** It is a bounded diagnostic of the
exact local QAT-effective-weight model, rank-32 q/v LoRA, and six physical GPUs
0–5. It performs no optimizer step, export, rollout, or Docker work.

The entry point reuses `qat_load_probe.require_lease` and
`qat_load_probe.verify_rank_gpu`. It requires `QAT_LAB_GPU_LEASE=1`,
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, exact `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`,
six ranks, the exact checkpoint path, 80 GiB available host RAM, and 18 GiB
free per GPU before loading. The preflight resolves each CUDA ordinal to a PCI
bus ID and NVML UUID, rejecting physical GPU 6. It requires another 5 GiB free
per GPU after loading, before model forward. Process-group timeout is 20
minutes; an external 25-minute timeout bounds the command.

## Parent-only conditional command

From repository root after a fresh lease and job reconciliation:

```bash
set -o pipefail
timeout 25m env QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 --max-restarts=0 \
  grpo_workstation_lab/adapters/qat_backward_probe.py \
  2>&1 | tee grpo_workstation_lab/experiments/qat_backward_probe.log
```

Expect one JSON pass line per rank, or a nonzero exit. The report includes the
rank's physical PCI bus/UUID, manifest-asserted checkpoint digest, selected
log probabilities and dense-reference values, relative hidden-gradient delta,
q/v LoRA B gradient norms, A gradient norm, frozen-base gradient count, memory
peaks, host/process memory, and elapsed time. Every rank executes the same
eight-token context and selects positions 5 and 7.

## Reference and acceptance checks

The training path uses existing `resum_training.selected_logprobs` with
`chunk_size=1`. An independent dense-reference expression computes the head
for both selected hidden states, applies Gemma 4's `tanh(logit/softcap)*softcap`,
then a full-vocabulary `log_softmax` and target-token gather. It checks the
selected values within 0.02 nat and `d(-mean logprob)/d(hidden)` within 5%
of the reference maximum absolute component. The head remains BF16 for both
paths; making a full FP32 copy of the large tied head would distort memory
evidence. The full forward/backward runs under PyTorch math SDPA only, with
`attention_backend="sdpa"`; unsupported attention settings and missing
Gemma 4 softcap fail closed.

The diagnostic starts with zero LoRA B and initialized A. A first backward
must yield finite, nonzero aggregate q and v LoRA B gradients; A's gradient
must be zero at this initialization. All frozen base parameters must have no
gradient. Rank-local shard squared norms are all-reduced for aggregate norms.
The source digest is taken from the existing inventory manifest and checked
against source size; this run does not rehash the 23 GB file.

**Scope of the reference:** the dense expression checks the selected-token
head computation and gradient entering the transformer on the *same loaded
model*. It does not independently verify model hidden states, full QAT-vLLM
log-probability parity, raw behavior probabilities, distributed reduction
against a single-process reference, 65,536-token memory, all individual LoRA
tensor gradients, or optimizer/resume correctness. This tiny probe cannot
qualify a GRPO update.

## Estimate and CPU evidence

The previous static plan estimates 61.39 GB of frozen BF16 text weights before
six-way sharding; ideal average is 10.23 GB per rank plus replicated tied
embedding/head, temporary all-gathers, and CUDA overhead. The eight-token
forward/backward should add little activation memory relative to weights, but
FSDP all-gather and autograd peaks are **unmeasured**. Reserve up to 25 minutes
and expect the post-load 5 GiB free-memory gate to stop the run if there is
insufficient headroom. That threshold is an admission guard, not a fit proof.

```text
benchmarks/.venv/bin/python -m unittest grpo_workstation_lab/tests/test_qat_backward_probe.py -v
Ran 3 tests in 0.727s — OK
benchmarks/.venv/bin/python -m py_compile grpo_workstation_lab/adapters/qat_backward_probe.py grpo_workstation_lab/tests/test_qat_backward_probe.py
exit 0
```

The tests cover lease/order refusal, the small dense softcapped reference and
hidden-gradient comparison, and mismatch rejection. They do not exercise the
full model or GPUs.
