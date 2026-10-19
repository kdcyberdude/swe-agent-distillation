# Official E2B Sudoku convergence comparison

This is the user-requested comparison against the official Unsloth Gemma4
E2B Sudoku GRPO notebook at `unslothai/notebooks@26a618143bb36ecb36050b1bcb38b602b64a2ee5`.
The original notebook and license are retained under
`/alex/gemma_swe_artifacts/rl_baselines_20261013/upstream/`.
This cohort uses the notebook's repeated strategy prompt, generated Sudoku
boards,4096-token limit, rank32/alpha64 adapters on all seven projection
targets, G2/accum2, temperature1, Adam8bit, weight decay.001, linear schedule
and the original six warmup updates. Its BNPO objective retains asymmetric.2/.28
clips, delta1.5, effective Unsloth KL weight.001 with its k3 clamps, and
truncated-completion masking. It is separate from32K adaptations,
native SWE GRPO/GSPO and the qualified32K six-GPU SFT MFU result.

Both arms use the same downloaded checkpoint, template, initial adapter,
GPU1 UUID, global batch, seed and schedule horizon. All six eligible cards
are reserved to isolate timing; only GPU1 computes. GPU6 is excluded.
No six-GPU MFU claim is made for this official single-GPU cohort.
The short pilot keeps the original60-step horizon and10% warmup. The two-hour
study extends the common linear horizon to1000 steps and retains six warmup
updates, chosen before its results, so both arms can keep training. This duration
extension is reported separately from the literal60-step notebook.
Record the effective `GRPOConfig`, rather than assuming unspecified defaults.

The Unsloth arm uses its actual FastVisionModel and patched GRPOTrainer.
The candidate uses native HF/PEFT, bounded selected-head checkpoints, and
the previously developed BMM global backward/local FlashAttention/frozen RMS
operations. These operations require fresh actual-input numerical checks in
this cohort. The frozen BF16 head accumulates logits into FP32 before softcap
and normalization, in both generation and scoring; its input VJP is checked
against the same represented operands in FP64. Stock BF16 head rounding failed
the fixed precision limits and remains a diagnostic control. Normalization
captures select positions with nonzero incoming gradients.
Stock TRL0.28 BNPO averages microbatch means; copied Unsloth2026.10.3
uses the accumulated global token count. `candidate.bnpo` preserves the latter
and has an exact CPU forward/backward comparison against the installed
Unsloth function, including its KL term, extreme masked logits and empty groups.

Training retains sampled strategy bytes, per-update rewards, entropy,
learning rate, gradient norm, parameter displacement and useful updates.
Every ten minutes, at a completed optimizer boundary, export the full adapter,
Adam state, scheduler, Trainer state and RNG. Report actual boundary lag.
The local queue bounds each stage below two hours; successive one-hour stages
resume state and accumulate at least7200 post-warmup training seconds.
Here the timing warmup is the first complete training cycle, which includes
initial compilation; the six optimizer learning-rate warmup updates are a
separate schedule setting. Resumed cycles, including cold compilation, count
after state loading. The full stage wall time includes loading and export.
Loading, compilation, checkpoint export and whole-job time remain separately
visible. A fresh-process restore check is required before promoting a resume
recipe. Checkpoints and failures are never overwritten.

The restore qualification forks the actual warmup checkpoint and compares its
next sampled responses, input IDs, all RNG states and post-update adapter with
the next update of the original live control. Exact repeatability is reported
separately from gradient accuracy. The retained Unsloth restart checks restored
the adapter, Adam moments, parameter groups, scheduler, random states, prompts,
sampled responses and rewards exactly. Bitwise post-update adapter repeatability
failed; that limitation remains separate from successful state restoration and
from the operation accuracy and convergence gates. A common nonzero-advantage
learner replay also compares loss and accumulated gradients without sampling.
Native continuation also requires a fork from a trained checkpoint. Its root
contains the default adapter and `ref/` contains the frozen reference;
Transformers5.8 loads only subdirectory adapters when both exist. The retained
first native continuation stopped at the exact-state assertion before any
update. Explicitly restore the root adapter before `train`, keeping parameter
identities and the reference intact, then check adapter/Adam/scheduler state
again at training start. A zero-learning-rate checkpoint alone cannot expose
this missing-load failure because its adapter still equals initialization.
The full-model Unsloth/native replay remains distinct from primitive accuracy:
its9.8% gradient difference exceeds the predeclared5% diagnostic, despite nearly
identical scalar losses. Module traces show identical embedding rows/outputs and
small decoder differences that accumulate; checkpointing changes native
gradients by0.78% with identical selected log probabilities. These diagnostics
are retained, and only the longer held-out comparison can establish comparable
training quality. Do not relabel numerical qualification as quality qualification.
The deprecated Transformers5.8
`warmup_ratio` alias overrides an explicit integer `warmup_steps`; duration
extensions omit that alias and assert the effective warmup count both before
and after Trainer construction. The retained first extension with100 warmup
updates is a failed configuration check, not the matched baseline.

Fixed fresh Sudoku seeds20000–20063 are disjoint from the notebook's training
seed range0–9999. Use the original game/executor on retained rollout strategies
for each ten-minute bin, and fresh checkpoint strategy samples for final
qualification. Strategies are the statistical units; puzzles solved by the
same strategy are correlated. Compare reward and solving quality against both
wall time and completed updates, retaining zero-variance/truncated groups.
The predeclared absolute success-rate noninferiority margin is.05, with paired
strategy sampling and uncertainty at the strategy level. A single paired
training seed establishes a pilot trajectory, not broad launch qualification.
Final checkpoint qualification samples at least128 fresh strategies per arm
with common sampling seeds. Sixteen independent G2 streams share each final
inference batch to amortize decode cost. Each pair has a private generator;
a final logits processor draws from its original categorical distribution
and hands HF's following sampler a point mass at the selected token. CPU
tests check repeated draws against independently seeded G2 calls, and the GPU
worker checks default/private CUDA draws and next RNG states before use, and
records actual generation time and peak allocated/reserved memory per batch.
This is restricted to the notebook's neutral temperature/top-p/top-k transforms;
training remains G2. Record actual processor calls and reject a bypassed sampler.
Disjoint seed blocks must use the same checkpoint and sampling settings, and
duplicate strategy seeds cannot count twice. It also requires noninferiority of the original
held-out reward within1.5 points, equivalent to.05 of the30-point solve bonus;
binary zero solving rates cannot hide worse partial progress. Bootstrap
clusters are the G2 sampling seeds, with lower97.5% one-sided bounds for both
fields to control the joint error at95%. A bootstrap of identical differences
also includes a finite-sample bound on unseen outcomes, using independent G2
seeds as its sample count. Zero-width empirical intervals cannot establish
certainty. The study targets288 fresh strategies per arm in nine32-strategy
blocks, enough for this constant-outcome bound to resolve the unchanged margins.
The reward range is[-22,32], including the original-20 import penalty; the
superseded192-sample preparation underestimated that range and was corrected
before any fresh evaluation samples were drawn.
Evaluate the unchanged initial policy through each provider with the same
288 sampling seeds and boards as well. Both first checkpoints have a zero
learning-rate update and must match all706 initial adapter tensors exactly.
Report paired initial-to-final quality changes separately from the final
candidate-minus-Unsloth comparison, so provider differences alone cannot be
described as learning gains. These intervals condition on the checkpoint
policies and board cohort; they do not measure variation across training seeds.
Nonfinite values or a significant persistent candidate quality drop block
qualification and trigger a retained-state diagnosis and fix.
For late quality regression, a separate likelihood audit samples one G2 draw
at a common trained adapter and compares actual generation probabilities with
teacher-forced learner probabilities. It retains the action IDs, masks and
both likelihood arrays. A backward pass consumes the real checkpoint graph;
no optimizer is created or stepped and parameters must remain exactly unchanged.
The one-percent RMS ratio diagnostic flags further investigation and does not
replace the FP32/FP64 primitive or held-out quality gates.
When the extended recipe overtrains, `select_checkpoint.py` selects the export
with the highest original total reward over its last ten G2 training groups;
all outcomes count and an earlier training time breaks ties. Preserve the final
two-hour comparison separately. Qualify the selected policies on the reserved
boards30000–30063, with no held-out score entering selection. The CPU-only
`rescore_new_boards.py` reuses identical initial/final/selected strategy bytes
on that new cohort and restores its process-local board settings even on error.
Rescoring never increases the number of independent strategy draws or training
seeds. Keep the original late regression visible and distinguish selected-policy
quality from stable convergence of the full duration extension.

Artifacts, source snapshots, caches, traces and per-stage plans are on
`/alex/gemma_swe_artifacts/grpo_convergence_20261014/`, with a repository results
symlink. Shared runtime/models remain read-only; no competing job is stopped.

CPU regression command:

```sh
UV_CACHE_DIR=/alex/gemma_swe_artifacts/grpo_convergence_20261014/cache/uv OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest -q benchmarks/training_perf/test_grpo_convergence.py
```
