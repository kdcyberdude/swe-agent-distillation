# Q0A8R OOM: next diagnostic proposal

**Observation.** Q0B completed an eight-token, six-rank math-SDPA QAT LoRA
backward with no optimizer (`adapters/qat_backward_probe.py:175-198`). Q0A8
and its no-gradient-checkpointing retry Q0A8R both exhausted device memory
before any completed backend receipt; their preserved `unit.log` files show
failed 232,783,872- and 962,592,768-byte allocations across all six ranks.
Q0A8R's only intended change was `--no-gradient-checkpointing`
(`experiments/Q0A8R/manifest.json`), so removing checkpointing alone did not
make that probe fit. There is no completed attention comparison to interpret.

**Code-path differences.** Both probes construct the same rank-32 q/v policy
and call `init_qat_fsdp2_policy`, which `fully_shard`s every decoder layer and
then the root policy (`adapters/qat_train.py:123-149`). Q0B calls the root
`policy(ids.unsqueeze(0))`, whose forward calls its text model without an
explicit 2-D attention mask (`benchmarks/resum_training.py:373-377`). Q0A8/R
instead calls `policy.text_model(...)` directly with an all-ones 2-D mask,
registers 60 attention pre-hooks, saves hidden states for checks, and then
scores/backpropagates (`adapters/qat_attention_probe.py:119-207`). Q0A8/R
also explicitly sets the attention implementation per backend and plans a
second Flex pass, though neither attempt finished the first SDPA pass.

**Hypothesis, unproven.** The direct child call skips the root policy's FSDP2
forward hooks. Installed PyTorch FSDP2 registers module forward pre/post hooks
(`torch/distributed/fsdp/_fully_shard/_fsdp_state.py:120-135`) and performs
root setup and parameter-group pre-forward work inside those hooks
(`_fsdp_state.py:290-343`). Lazy root identification follows the first FSDP
state forwarded (`_fsdp_state.py:172-205`). This is a plausible source of a
different sharding/lifetime path, especially for non-layer policy parameters;
it is **not** proof that bypassing the root caused OOM. The explicit mask,
hooks, retained tensors, and 8-token scoring path also differ. Gemma4TextModel
creates full/sliding causal masks from its `attention_mask` argument
(`transformers/models/gemma4/modeling_gemma4.py:1620-1703`), so the mask
difference must be checked, not assumed equivalent.

**One bounded next probe for parent review.** In a new no-update six-rank
diagnostic, reuse the Q0A8R checkpoint, eight IDs, q/v rank 32 and math SDPA,
but run exactly one root `policy(ids.unsqueeze(0))` forward plus selected-token
backward, without gradient checkpointing or the 60 pre-hooks. Stop after this
single SDPA pass; do not run Flex or a 1,025-token case. Record pre/post-load
free GPU memory, allocated/reserved peaks, explicit phase markers (root
pre-forward, text-model pre-forward, first/last layer, selected head,
backward), finite gradients and frozen-base audit. Preserve six-rank GPU UUID
checks, host/swap telemetry, a timeout, and an early abort if post-load free
memory or estimated reserve violates the existing lease limits. Parent must
reconcile live jobs and authorize the GPU lease. A pass would show that this
root path fits and provides a reference; it would not isolate root hooks from
the other removed differences or qualify long-context training. A failure
would preserve exact phase and memory evidence for the next hypothesis.
