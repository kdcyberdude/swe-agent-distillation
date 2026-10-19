# Native MTP committed-position witness

V242 first proved native MTP compatibility on both physical GPU0/SM120 and
GPU2/SM89. Both use the original QAT/BF16 target, public BF16 assistant at
revision `2d874ef7d29f9a30599a1e4b3c1cbc9595f005df`, native V2 Gemma4Speculator,
two drafts and standard rejection verification. Actual proposal/verifier
calls, shared target embedding and all four target KV-sharing objects passed.
The [closed compatibility audit](../mtp_native_compat_v242/closed_audit.json)
retains all five replies and raw acceptance counters per architecture. This
does not establish task quality, throughput or MFU.

The assistant's initial V238 download completed all six immutable files but
failed a literal added-token annotation comparison. That failure remains
retained. [V244](../gemma4_mtp_assistant_v237/effective_token_ID_audit_v244.json)
then independently verified every payload SHA, exact base and effective merged
token-to-ID maps, and the matching tokenizer processing components. The sole
target-only annotation redundantly marks `<|video|>` at its already identical
base ID 258884. These language-only witnesses use original target token IDs,
and native MTP uses the target tokenizer. No tokenizer bytes were changed.

V251 adds a separate strict MTP2/V2 observer while reusing the original
committed-position arithmetic and native scheduler hooks. It preserves the
legacy V1/ngram observer's guards. The five original V242 calls include
128/1/2/17 greedy caps and a cached cap128 sample with temperature0.2,
top-p0.95 and seed42. Actual per-response cache hits are authoritative.

Success requires native runtime checks plus unique completed request IDs,
uncached prompt counts, emitted tokens, final cursors and per-request and
aggregate canonical target FLOPs. Raw accepted drafts cannot substitute for
committed outputs. Drafter and rejected/unused work earn no useful target
FLOPs; their wall time remains part of any future measurement.

[37 CPU regressions passed](CPU_regression.json), but both native witnesses
[failed before inference](closed_audit.json): the engine passes `vllm_config`
by keyword while the new adapter named its constructor parameter `config`.
The original logs, snapshots and partial outputs are retained. A regression
reproduces this exact failure and passes after correcting the parameter name.
The [V255 successor](../mtp_committed_positions_v255/prepare.py) preserves the
same accounting arithmetic and model/sampling settings and adds that native
constructor regression. V251 provides no native accounting qualification and
admits no full ADK trial.

Each raw preallocated 128MiB ledger stays on the artifact disk. Its SHA and
byte-exact metadata and every nonzero step are retained; only unused zero
sentinels are omitted from the active view. Failed or partial attempts remain
evidence. Task accuracy, CUDA graphs, DP6 performance, power/bandwidth and
600-second/all-ten-minute >50% useful MFU remain unqualified.
