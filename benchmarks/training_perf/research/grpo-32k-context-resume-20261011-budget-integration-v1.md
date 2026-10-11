# Combined 32K ContextManager private fork

This is a default-off fork of the actual `benchmarks/resum_context.py`, not a
second generic budget helper. The original source and root
`benchmarks/training_perf/context_contract.json` are hash-pinned and unchanged.
`budget-fork-v1.py --prepare` emits a source-only fork and a forward/reverse edit
receipt. Every inverse is checked in order and restores the exact original bytes.
Importing the generated source only defines the original functions and class.

The fork requires exact mode and a 32,768 combined ceiling. Acting grants
`min(requested_output,32768-actual_rendered_prompt_tokens)`, accepts one remaining
token, and refuses dispatch with a `compaction_required` event when no room remains.
It retains the source's native `/tokenize` request with full messages, tool schema
and summary template options, verifies exact integer token IDs/count agreement,
and records actual IDs, requested/granted output and combined reservation.
The summary path preserves its original chunk selection that reserves requested
summary output before dispatch; therefore its admitted requests also satisfy this
minimum rule. Source spans and hashes remain in the incremental compaction ledger.

Every existing bounded-message use now records working-copy truncation with role,
tool ID, original and resulting hashes, original/result character counts and the
chosen bound. This includes emergency 4000/1000/250-character fallback and append
mode's preexisting bound. Recent-mode block removal also records its source span
and hash. Durable trajectory entries are unchanged. No sampler, model query,
reward, step count, action mask, old-q or summary content validation was replaced.
The broader one-token behavior is a new cohort change and cannot be retroactively
attributed to the old 512-minimum rollout baseline.

`budget-tests-v1.py` executes this actual fork using a deterministic stdlib-only
mock `/tokenize` transport and original query/summary methods. The retained JSON
reports 23 passing checks: balanced 16K+16K; 32767+1; unchanged short output caps
and sampler values; full/overflow rejection without model dispatch; multi-turn
tool/schema/template recounting; exact-ID/count rejection; real source incremental
compaction; fallback truncation ledger; durable-source preservation; exact patch
inversion; and absence of Torch. This is not a real tokenizer or GPU qualification.

## Thin full-cycle integration, held

For a newly pinned small packet, the existing private runner binding in
`e2b_offpolicy_parent_v4.py:context_class` can obtain `ContextManager` from this
fork's `context_class()[0]`, replacing only the old two-literal source rebase.
Retain `bind_runner`'s actual `run_mini` import seam, original task #5
`fastapi_14301`, seeds 731731–731736, eight steps, 512-token acting cap, 512-token
summary cap, threshold 16384 and original sampling/reward/update semantics.
The new packet/source manifest must pin the fork, context contract, generated
source and parent integration. Do not reuse the old source hashes or AP authority.
Large task #6 `rich_3882` retains seeds 2026092900–2026092905 and output cap 2048;
the same class only applies where that native actor route actually uses this
ContextManager. Other routes still need their own exact request-ledger binding.

The small learner gate is deliberately unchanged. Only after root accepts
represented 32K attention forward/backward numerical qualification, finite
gradients and a bounded genuine 32K learner memory check should a *new admission
source fork* change both `e2b_offpolicy_admission_v1.py:135` checks together:
packet `learner_sequence_max == 32768` and each segment `len(input_ids) <= 32768`.
Admission must also require that new qualification receipt and its source/input
identity. Preserve every density, actor epoch, arithmetic, numerical and restore
gate. No 8K evidence may be relabeled as 32K evidence. Root owns this integration
and the machine-readable context contract; this preparation does not activate it.

Before dispatch, join recorded IDs to native prefill IDs, verify actual server
max_model_len/KV descriptors, and validate terminal prompt/generated counts against
the grant. The exact HTTP renderer/native join and terminal generated-ID accounting
remain runtime requirements outside these mocked source tests. Actor teardown,
update/export/reload and Adam/RNG restore must be included in a later full cycle.
No whole-cycle speed, utilization, resident-memory or training-quality claim is
made by this source preparation.
