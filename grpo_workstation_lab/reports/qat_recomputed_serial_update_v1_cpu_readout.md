# BF16 nested checkpoints and serialized update/resume candidate

## Implementation

[The new training entry](../adapters/qat_recomputed_serial_update_v1.py) selects the nested MLP/q/v/q-normalization factory, explicit `save_on_cpu(pin_memory=False)` and the existing one-real-segment-per-round K6 schedule. Its segment helper returns a Python number after backward, releasing its loss graph and locals before the next forward. Each rank performs loss/backward for its original real segment or a two-token zero-advantage pad; multiplication by six retains the existing FSDP rank-average objective.

[The BF16 factory and loader](../adapters/qat_bf16_recomputed_policy_v1.py) make both the frozen QAT-effective base and rank32 q/v adapters BF16 before sharding. The original adapter formula explicitly casts inputs to FP32; the new formula uses the adapter weight dtype. Initialization draws the same FP32 A values with seed 7, then casts them to BF16; B starts at zero. The real meta topology retains q60/v50/q-norm60/MLP60, tied embeddings/head, rank32/alpha64 and state keys. The six-rank loader casts every loaded tensor to BF16 before DTensor distribution. No real QAT tensor was loaded in these checks.

The entry supports an explicit 32768 or 65536 combined training ceiling. Preparation must supply exact input and output counts for every request, each at most 32768, summing to the segment length and agreeing with the action mask. It requires six distinct same-task attempts, one QAT policy/checkpoint, binary verifier rewards and the frozen training partition. The bounded update still permits at most 256 segments. Identical rewards produce a zero-variance skip before model loading.

All real actions in all prepared segments have a pre-update parity gate of 0.02 mean and 0.10 maximum nat error. The code provides backward-only and one-update modes, BF16 safetensors export with a byte-preserving hash, updated-adapter reload comparison, all-six-rank optimizer/RNG persistence and resume. Resume binds base/adapter/source/contract/policy identity, verifies state-file checksums and consumed prepared-group hashes, and restores optimizer and RNG state. A requested learning rate differing from the saved optimizer rate is rejected before a step.

## CPU evidence

[The first six checks](../experiments/RECOMPUTEDSERIALUPDATECPU1/first_test_command_result.json) passed in 0.814 unittest seconds on synthetic CPU values and actual real-model meta construction:

- BF16 meta topology/state/parameter identity and exact zero-B projection outputs, with finite BF16 B gradients and zero A gradients for the zero-B fixture.
- Saved native input-storage release after the helper returns while the two-layer policy remains alive.
- Positive and negative scoped loss and every adapter gradient exactly equal to the existing unscoped loss entry on the same BF16 policy.
- Combined 65536 input/output metadata acceptance and rejection of separate-limit violations, nonbinary or synthetic reward fields. These reader fixtures contain fabricated provenance; they are not genuine verifier rollouts.
- Actual BF16 export, adapter/AdamW/RNG reload and a second CPU update exactly equal to uninterrupted continuation, with consumed-group and state-corruption rejection.
- Actual CPU preflight on the real meta factory, GPU lease rejection and zero-variance skip. No GPU execution record was created.

The resume fixture creates six optimizer/RNG files from one CPU optimizer. It exercises file selection and integrity, without six distributed workers. The full-model GPU loader, all-action parity and FSDP accumulation/optimizer/export/reload paths remain unexecuted.

A resume LR mismatch was found before freezing the candidate. Only `restore_resume` changed in the training module, with one added fault check. [Two targeted checks](../experiments/RECOMPUTEDSERIALUPDATECPU1/resume_lr_checks_command_result.json) passed in 0.267 seconds: repeat the affected actual continuation check and reject a requested LR mismatch. There are seven unique checks; the other passing checks were not rerun.

## Full 60-layer lifetime witness

[The bounded CPU v2 probe](../experiments/SERIALBF16LIFETIMECPU2/result.json) uses the actual scoped helper on a retained synthetic 60-layer policy with BF16 base, adapters and gradients. One process sequentially replays six rank schedules: six original synthetic segments and 30 two-token pads, 36 cases total, at lengths 2/17/65/129. It clears gradients per case to isolate lifetime; it does not exercise distributed gradient accumulation.

Every case observes 60 distinct native layer-input storages alive before backward and **all 60 expired immediately after the helper returns, without forced GC, while policy parameter identities remain unchanged**. All adapter gradients are present, finite and BF16; real fixture cases have at least one nonzero gradient, pads have zero gradients, and frozen-base gradients are absent. Worker duration is 13.976 seconds. This CPU time does not predict GPU training duration.

The first [v1 attempt](../experiments/SERIALBF16LIFETIMECPU1/parent_terminal_summary_v1.json) failed an overstrong assertion that each real segment must have a nonzero gradient. Its fixture supplied arbitrary old log probabilities of -4, which can place all terms in the clipped region. The precise failed rank/score was not saved. V2 captures behavior log probabilities from the same synthetic CPU policy and makes one bounded retry. Both sources, manifests, logs and terminal records are retained.

[V2 terminal accounting](../experiments/SERIALBF16LIFETIMECPU2/parent_terminal_summary_v1.json) binds PID 590528, start ticks 5159089, invocation `5eca6af68dea4e90b8edc78efb59f4fb`, the raw result and 61 archived sources. Both CPU leases are ended, their processes/cgroups gone or empty, and the second unit completed successfully. Both use zero GPUs/Docker/ports, two CPU threads, an 8+32 GiB host request and 120+20-second bounds. V2 terminal `MemoryPeak` is unset; a full host-memory peak is not qualified.

The probe executed the archived module before the LR fix. Its `backward_segment` and every function except `restore_resume` have unchanged ASTs in the final candidate; the actual resume checks were then run against the final source. [The assessment](qat_recomputed_serial_update_v1_cpu_candidate.json) records executed and current hashes, the 56-file final candidate snapshot and these distinct scopes.

## What remains

The [previous lifetime finding](qat_recomputed_checkpoint_lifetime_cpu_v1_readout.md) left one input alive while its observer caller remained active. This new helper demonstrates complete release with a retained policy on this synthetic CPU layout. Real device-to-host copies, CUDA allocation, H5376/50v geometry, FSDP collectives and 32768/65536 memory/time are still unqualified. CPU storage expiration proves no full-model fit.

The new entry requires `qat_recomputed_serial_preparation_v1` evidence and a separate parent registry binding exact current sources, inputs, resume state, runtime mode, raw tiled-CUDA/policy/resource prerequisites and an independent review. Optimizer mode additionally requires reviewed 32k backward evidence. A complete GPU launcher/executor/monitor/resource manifest and original-unit readiness handshake still need to be supplied and reviewed. Independent reviewer authorization remains pending, and no GPU training admission is issued here.

Next: qualify the actual tiled CUDA primitive on both GPU types and the correct BF16 server/learner policy; collect a genuine source-compatible K6 group with exact request budgets; measure leased no-update 32768 backward and a justified 65536 case; perform update/export/server synchronization and distributed resume; then pilot/held-out/summary-fidelity/full controlled inference and actual 32768 input plus 32768 output in one call. The full reproduction remains incomplete.
