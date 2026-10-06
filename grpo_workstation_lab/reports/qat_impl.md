# QAT rank-32 training qualification, CPU stage

Observed 2026-09-28. This is a bounded **CPU/static qualification** plus an
untested guarded full-model update entry point, not a measured GRPO update or
a compliant training backend. No GPU, model copy, package install,
server, task runner, or weight file was changed.

## Evidence and result

- `models/gemma-4-31b-it-qat-w4a16-ct/config.json` specifies Gemma 4,
  `pack-quantized`, symmetric 4-bit group-32 linear weights. The source
  `model.safetensors` is 23,265,352,448 bytes. The exact q projection used was
  `model.language_model.layers.0.self_attn.q_proj`.
- `benchmarks/.venv` has torch 2.13.0, Transformers 5.17.0,
  compressed-tensors 0.17.0, vLLM 0.30.0, and no PEFT package (`importlib.metadata`).
- `benchmarks/.venv/lib/python3.12/site-packages/transformers/quantizers/quantizer_compressed_tensors.py:47-49,115-128,145-159`
  says the regular path dequantizes at load (`dequantize=True`) or on first
  forward (`dequantize=False`); its `is_qat_trainable` requires dequantization
  for a compressed checkpoint. `compressed_tensors/linear/compressed_linear.py`
  rejects the old compressed-forward wrapper. vLLM's
  `model_executor/layers/quantization/compressed_tensors/compressed_tensors.py:808-819,990-1039`
  selects WNA16 and dispatches to a quantized scheme's `apply_weights` for serving; it is not an
  established autograd training path. Thus installed HF/CT cannot preserve
  packed INT4 throughout a rank-32 LoRA train step by merely loading this
  model. A separate trainable compressed kernel would need its own backward
  and parity qualification.
- `adapters/qat_train.py probe-projection` reads only the real packed layer-0
  q projection from the checkpoint through `safe_open`, decompresses it using
  the installed `PackedQuantizationCompressor`, and computes one CPU forward
  and backward with a frozen BF16 base and rank-32, alpha-64 FP32 LoRA. Output:
  dequantized shape `[8192, 5376]`, packed SHA256
  `e6114b0a88e8daceef52c0b315dc52a8a4e42328474fe90f15fb3f69744c67d5`,
  finite loss `1.0890886783599854`, LoRA B gradient norm
  `0.20012590289115906`, and unchanged base. This establishes a local
  dequantization/autograd path only for one projection. It does not test the
  full model, optimizer, adapter export, QAT-vLLM parity, or rollout replay.
- `adapters/qat_train.py plan-full-model` constructs the text-only Gemma 4
  rank-32 q/v LoRA model on meta and checks every parameter name against the
  real safetensors header. It found 410 complete packed and 423 plain source
  mappings, with zero missing. The unique frozen base has 30,697,345,280
  parameters or 61,394,690,560 BF16 bytes; 43,827,200 FP32 LoRA parameters
  add 175,308,800 bytes before gradients and AdamW state.

Commands from repository root:

```bash
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_train.py preflight
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_train.py plan-full-model
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_train.py probe-projection
benchmarks/.venv/bin/python grpo_workstation_lab/tests/test_qat_train.py
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_train.py train-step
```

The current test returned `Ran 2 tests in 3.323s`, `OK`. The last command intentionally
exits 2 and directs GPU work to the lease-guarded updater after full-model
memory, parity, and K=6 rollout validation. A first attempt to run `python -m pytest` failed because
pytest is absent in `benchmarks/.venv`; the test uses standard-library
`unittest` instead. No package was installed.

## Concrete six-GPU dequantized update path

`adapters/qat_full_update.py` is an experimental first-update entry point. It
uses the existing `resum_training.make_policy`, selected-token log-prob,
advantage, segment schedule, clipped surrogate, adapter export, and reload
helpers. Its QAT-specific loader wraps each of the 60 text layers in FSDP2
across six CUDA ranks. It reads the one original QAT safetensors file once per
rank, dequantizes each of 410 packed linears with the installed
`PackedQuantizationCompressor`, then distributes each effective BF16 tensor to
the rank-local FSDP shard. Plain checkpoint tensors are mapped directly.
The frozen tied embedding/head remains replicated, as in the existing BF16
loader. LoRA A/B remain FP32. This preserves the QAT checkpoint's effective
dequantized weights, rather than loading the separate BF16 base checkpoint.
GPU logit parity against QAT vLLM remains unmeasured, so semantic equivalence
is still a gate, not an asserted result.

The updater requires exactly one preselected train-partition task with six
distinct complete attempts, one policy checkpoint and digest, real grader
rewards, at most 256 segments and 8,192 tokens per segment. It audits raw
selected-token log probabilities before any gradient, rejects zero-advantage
groups, applies the existing population-standardized advantage and clipped
ratio with epsilon 0.2, KL coefficient 0, and divides each segment by its
episode's total action tokens and by six. This gives each original episode
equal weight even when calls or compactions differ. It saves the adapter and six optimizer shards, checks an adapter
change and export/reload output parity, and marks resume untested. The exact
objective is a **short-context diagnostic proposal**; the parent/evaluator
must approve its sampler and objective contract before interpreting learning.

Conditional command, **not executed** (parent must grant a six-UUID lease,
reconcile physical GPU mapping, and provide a six-rollout QAT capture with a
verified full-file SHA256):

```bash
QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 \
  grpo_workstation_lab/adapters/qat_full_update.py \
  --rollouts /absolute/path/to/prepared_rollouts.json \
  --provenance /absolute/path/to/prepared_rollouts_provenance.json \
  --output /absolute/path/to/new_update_dir \
  --policy-version base --next-policy-version qat-step-1 \
  --base-sha256 <sha256-of-original-model.safetensors>
```

This has passed syntax compilation and CPU/static mapping checks only. No
six-way HF-vLLM parity, FSDP load, attention parity, optimizer step, adapter
serve parity, or peak memory result exists yet. The CLI lease guard will refuse
GPU execution without `QAT_LAB_GPU_LEASE=1`.

### Q0L device-order correction

The real Q0L launch was stopped after its local rank 5 resolved to physical
GPU 6 while physical GPU 5 remained idle: `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`
alone did not establish physical ordering on this host. The updater now
requires `CUDA_DEVICE_ORDER=PCI_BUS_ID` before CUDA import/use. Before setting
the device, initializing NCCL, or loading weights, each rank asks CUDA runtime
for its local ordinal's PCI bus, maps that bus to the live UUID reported by
`nvidia-smi`, and checks both against its rank's allocated entry in
`inventory/hardware.json`. It rejects GPU 6 even if the visible-device string
looks correct. This correction has CPU unit coverage for the rank-5 GPU-6
misroute; a fresh leased run must verify the six live `preload_gpu_identity`
events. No GPU was used for this code change.

For each task, the diagnostic minimizes the sum over its six episodes of the
mean masked action-token loss, divided by six. At an action token with old raw
log probability `o`, new raw log probability `n`, and group-standardized final
reward advantage `A`, that loss is `-min(exp(n-o) A,
clip(exp(n-o), 0.8, 1.2) A)`. The existing helper clamps `n-o` to `[-20,20]`
before exponentiation. Tool, prompt, and copied-summary tokens must have a
false action mask in the supplied capture. There is no KL term in this first
diagnostic (`coefficient=0`). The updater checks old/new raw log-prob parity
before backward but does not independently validate the capture's sampler
transformation; that remains a prerequisite for objective acceptance.

## Resource and objective gate

The actual packed file is 23.27 GB decimal. The meta-counted BF16 base is
61.39 GB decimal, about 10.23 GB per GPU for an ideal six-way shard, before
replicated tied embeddings, FSDP all-gathers, LoRA/AdamW, activations, and
runtime buffers. This is a lower-bound planning estimate, not a measured peak.
The probed q projection alone is
8192 × 5376 × 2 = 88,080,384 bytes in BF16. The complete model's exact
dequantized parameter bytes, sharding behavior, host/GPU peaks, and 65,536
token activation cost remain unmeasured. Parent authorization and a resource
lease are required before a full-model GPU experiment.

The broader GRPO objective is documented in
`reports/evaluation_contract.md`: six independent clean attempts per task,
population-standardized group advantage, raw old log probabilities under
exact pre-action contexts, clipped importance ratio, masked non-action tokens,
and equal episode weight. Epsilon, KL/reference coefficient, exact reduction,
and an accepted behavior-sampler correction have **not** been frozen for a
compliant QAT implementation. Existing `benchmarks/resum_training.py`
hardcodes a BF16 checkpoint and four-rollout group, so reusing its train-step
would violate the model and K=6 contract. The simple `qat_train.py` CLI refuses
`train-step`; the guarded `qat_full_update.py` explicitly fixes a diagnostic
objective and source provenance.

Next qualification is a parent-leased full-model dequantized load with rank-32
q/v adapters, short exact-token forward/backward, base fingerprint, raw
log-prob parity against QAT vLLM, and measured memory headroom. Only after
that and a frozen K=6 capture/objective should a real update be scheduled.

## Objective and checkpoint audit, 2026-09-28

Observed code path: `adapters/qat_full_update.py` applies each segment's
`resum_training.clipped_grpo_loss` sum divided by the **original episode's**
total action-token count and by six. Zero-advantage padding runs a forward and
backward but contributes zero gradient. It multiplies local loss by six to
offset six-rank gradient averaging. `tests/test_qat_full_update.py` compares
this schedule against a single-process six-episode reference with uneven
segment counts and padded ranks; scalar loss and every token gradient agree.
It also checks beneficial ratio clipping and the Gemma 4 tanh logit softcap
before selected-token normalization. This is CPU algebra evidence only; FSDP2
reduction semantics and vLLM raw-probability semantics still need a leased
model/server comparison.

Surgical changes: before backward, after backward, and after the optimizer
step, the updater asserts every non-LoRA parameter is frozen and gradient-free.
It hashes small rank-local BF16 samples from an early q projection, late v
projection, and final layer norm before and after the step; any sampled change
aborts. These are sentinels, **not a full-base hash**. It records all six ranks'
segment losses rather than only rank 0's. Adapter, optimizer shards, and
metadata now write under `<output>.partial`; rank 0 renames that directory to
the final output only after all ranks pass adapter export/reload. A failed run
leaves the partial directory for investigation. This gives atomic visibility
of the final checkpoint path, but does not yet provide fsync durability or
restorable optimizer/RNG/policy-version resume.

CPU command:

```bash
benchmarks/.venv/bin/python grpo_workstation_lab/tests/test_qat_full_update.py
```

Result: `Ran 4 tests in 1.982s`, `OK`; `py_compile` passed for the updater.
No GPU or Docker command was run for this audit.

**P0 before any optimizer run:** a new real K=6 group needs nonzero reward
variance and provenance marked learner-compatible; R0SMOKE has six zero
rewards and its proof explicitly says learner-compatible false. A trusted
server/learner parity audit must establish that old selected-token values are
raw pre-sampler log probabilities under identical Gemma 4 token contexts and
softcapping; the current sparse audit and 0.1/0.5-nat tolerances are too
permissive to certify that. The leased full-model load and memory fit must
pass, followed by a short forward/backward and per-target q/v gradient check.
Atomic visibility alone does not satisfy the contract's complete resume gate;
an optimizer/RNG restore and duplicate-update prevention test remains before
claiming a complete cycle.
