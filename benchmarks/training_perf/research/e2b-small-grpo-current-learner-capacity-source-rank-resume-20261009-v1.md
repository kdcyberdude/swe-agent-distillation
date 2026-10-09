# Current small-GRPO capacity decision

TRAIN29 is a genuine six-attempt zero-variance group; retain the original skip.
No learner update or complete-cycle speed has qualified. Four actual full segments
exceed8192:9227,15988,14248 and15944.

The selected learner casts K/V before shared-head expansion and computes dense
FP32 scores, softmax and AV; the body remains BF16. For batch1 and8heads, a single
attention matrix occupies `8*T*T*4` bytes. At15988 tokens this is7.62 GiB;
multiple scores/probability/gradient tensors and the model must also fit. This
is one-tensor arithmetic, not an observed allocator peak or an OOM prediction.
Checkpointing does not eliminate the one-layer dense matrix.

First prepare a retained-input query-tiling/recomputation screen, then validate
long-record forward/backward capacity without changing tokens, masks, actualq,
shared-KV reduction, clipped objective or learner quality gates. Local-window
work removal is a second structural path:28 of35 layers have window512, but the
current implementation still forms dense QK. Both paths need numerical evidence
before timing and genuine learner/full-cycle qualification before promotion.
Reuse matching references; dispatch no new FP64 training or probe.

The next original frozen TRAIN task is#31 `fastapi_9425`;#30 is outside the TRAIN
selection. This uses canonical ordering and reads no next-task outcomes.
Collection remains held for exact source/reset/actor/learner admission; repeating
TRAIN29 or inventing nonzero rewards would not resolve the dependency.

See the companion JSON for source identities, actual records and explicitly
unqualified tile-storage scenarios. No GPU/framework/model/archive was used.
