# Learner v5 independent CPU review

Decision: **source controls approved, unbound to execution**. No GPU or optimizer admission marker is issued.

## Exact candidate

Candidate record SHA256: `60cf1549e551ee01e986c371287a1a1125d3da47f125c5787441251a54960ba8`. All **75 live source pins** match. Learner v5 source SHA256: `3b098c4ecbce270745b0d9072d3d0958fb9c45ad9aef4a9284d543c38e5f131b`.

The cloned numerical functions retain previous v3 bytecode/defaults and use v5 globals. All global lookups resolve, including the actual factory3 selection, public softcap-wrapped update and new source/admission paths. Export/resume contract metadata preserves v5/grouped-attention/BF16-softcap identity; rank32, alpha64, base identity and other JSON behavior remain unchanged.

## CPU evidence

Four focused tests executed against learner v5 and passed: exact 32768 boundary plus one-token rejection, 65536 CLI rejection, tiny BF16 export/optimizer/RNG resume matching a continuous second step, and requested learning-rate rejection. The resume test also rejects a consumed group and corrupted optimizer state. Actual meta factory checks selected grouped attention3 with BF16 parameters and a tied head. Public update callback binding restored correctly on success, exception and nesting.

The exact fixture/command/raw output are embedded in the JSON. CUDA devices were hidden from process start; no CUDA initialized. Tiny CPU AdamW steps occurred solely in temporary fixture state; no real K6 or production optimizer step occurred. The tests exercise constituent numerical/export/resume functions; they do not run the production six-rank update end to end.

Author resume v1 failed at its final CUDA-uninitialized assertion and the next setup after incidental CUDA initialization. That failure remains preserved. Author v2 changed only CPU device visibility and passed; its exact hashes and raw evidence are bound. The failed attempt is not passing evidence.

## Remaining gates

Real execution still requires a passing actual full-model 32768 backward terminal audit, new matching factory3/grouped-attention actor/learner raw numerical parity, six genuine externally rewarded same-policy training attempts, source-compatible preparation, separate exact execution review and fresh original-owner/resource admission. Existing replay4 failed and cannot be used as a passing prerequisite; inherited descriptive replay4/CPU17 metadata is historical only. V5 admissions are absent.

The six optimizer/RNG rank files in the CPU test come from one tiny fixture, not FSDP ranks. No checkpoint values, CUDA/FSDP/NCCL, real memory fit, genuine update/export/sync/GPU resume/evaluation or task-quality result is qualified. Prior failures remain unchanged; exhaustive repeats remain deferred.

JSON SHA256: `4144af4385c249c61b4216dec5a0af01a0b13d2033b3af9f542c5b962968105a`.
