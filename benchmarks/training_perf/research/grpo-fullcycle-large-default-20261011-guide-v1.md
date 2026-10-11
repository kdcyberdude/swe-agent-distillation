# Large GRPO native learner: executable preparation and critical path

This packet is default off and source only. It uses inherited agent settings and
owns only `grpo-fullcycle-large-default-20261011-*`. Its CPU proof reads 73 KiB of
source, imports no framework, reads no checkpoint payload and calls no GPU,
queue, AP, lease, service or actor. Root retains every GPU allocation decision.

The target remains original TRAIN task **#6 `rich_3882`**, original six seeds,
rank32/alpha64 q/v LoRA, population-standard-deviation K6 advantages, clipped
ratio epsilon0.2, zero KL coefficient, mean over nonempty compaction intervals
and mean over action tokens within each interval. A segment has at most32768
combined prompt/reasoning/generated IDs with its exact original action mask.
Zero reward variance continues to produce zero optimizer steps. Natural short
episodes are valid but do not qualify32768 attention or the16K+16K boundary.

## First blockers, located in original sources

1. `resum_grpo_training_native_value_v1.py:paper_segment_loss` uses
   `current + (surrogate - surrogate.detach())`. The current values come from
   the native actor, but the derivative is the separate custom learner. This
   is explicitly disclosed in the retained source; it cannot establish genuine
   full-policy native gradients. `resum_grpo_training_v1.py:backward_segment`
   also saves tensors through `old.activation_storage_context('cpu')`.
2. Factory25's underlying loader materializes dense represented base weights
   and its native cache can load packed state from the checkpoint. The existing
   GPU grouped raw-owner preparation is the useful resident replacement. Its
   current executable operation covers only layers56–59. A full60 group
   forward/recompute/VJP lifecycle remains a dependency.
3. Installing that raw owner removes410 dense projection parameter keys.
   `qat_full_update.py:FROZEN_SAMPLES` still names dense layer0 Q and layer58 V
   keys. Its old sentinel reader therefore fails with `KeyError` before the
   audit/backward. The new binding requires an explicit GPU raw-state sentinel
   callback covering the **same represented original sentinel values** and
   immutable packed/scales state; the original freeze checks remain unchanged.
4. Native projection equality alone is not full-policy equality. The actual
   actor IR norm rounds before learned-weight multiplication; Factory25's C
   norm forward has a different rounding contract. Attention/RoPE/head and
   native LoRA expansion must also agree with the current acting policy.
   Reusing Factory25 unchanged cannot silently earn exact native-policy status.

## Executable pieces

`projection-v1.py:represented_weight` generalizes the already proven original
layer0 Q CT inverse to each original group32 text projection. Its unpack/scale
loop is AST-identical after substituting N/K for fixed Q dimensions. It decodes
**original CT packing**, not prepared Marlin storage. Temporary int8 rows are128;
the whole temporary represented BF16 projection is capped at512MiB. No whole
model dense mirror is constructed. Other original projections still need their
own source/header/representation checks; Q's successful operation is not a
universal checkpoint witness.

`projection-v1.py:build` accepts Torch and an exact source-pinned native forward
already tied to the original packed/scales and fused output slice. The forward
returns that output directly, with no row split, detach/add/sub proxy or dtype
conversion. Backward reconstructs BF16 W on the same GPU and executes
`G.reshape(-1,N).matmul(W)` with the original FP32 accumulation control, then
releases W. It allows up to32768 original rows; that source guard does not prove
M32768 numerical accuracy or fit. The callback's input/output geometry, original
state versions and stream lifetime are checked. There is no frozen-base dW.

`projection-v1.py:lora_screen` runs genuine `torch.autograd.backward` through the
**original** `qat_bf16_recomputed_policy_v1.py:bf16_lora_forward` callable, with
native base output and trainable original rank32 A/B. It returns CUDA forward,
dX, dA and dB for declared reference checks. The small modules start on meta,
then receive exact cloned A/B, avoiding disposable CUDA initialization/RNG draws.
Use B=0 and nonzero-B fixtures. With B=0 the expected dA is zero and dB is
nonzero; rejecting all zero A gradients would incorrectly reject a real first
update. This operation does not step Adam, collect a rollout, export an adapter
or claim native LoRA-kernel equivalence.

Full policies should reuse the exact original `RawOwner` / `OwnerFixedBase` and
the SFT agent's grouped GPU transport. That owner already returns native Marlin
outputs directly and saves only the original projection descriptor/generation;
its input VJP decodes the original projection transiently on the GPU. Do not
install the operation-only closure with a full packed-model copy on every rank.
Canonical packed shards, group slots and exact lease-before-VJP ownership must
stay resident and retain the original owner class so the existing transport's
closure checks continue to apply.

`learner-v1.py:bind` creates a **private** namespace from original
`resum_grpo_training_v1`, not the native-score-surrogate adapter. The original
complete-K6 parser, segment loss bytecode, schedule, AdamW call, clipping,
consumed-group history, adapter exporter, reload and per-rank Adam/RNG restore
functions remain inherited. The selected-score facade binds the original
`qat_bf16_softcap_logprobs_v1` arithmetic: head output dtype softcap followed by
FP32 log-softmax, exact preceding positions and chunk128. Shared imported
modules are not patched. There is no added KL or replacement of behavior scores.

The replacement backward encloses actual forward **and** backward within
`resident_execution(policy)` and preserves the original world-size scaling.
The caller must supply the all60 execution scope, resident factory, exact
native-policy guard and frozen-state sentinel callback. The original audit now
computes genuine learner scores, so existing actor/learner mismatch gates remain
effective. The original export and restore code runs only under new typed
admission/review kinds and new source/admission paths. This packet creates
neither file nor authority. Its bound CLI rejects standalone execution.

## Next bounded decisions for root

1. Reuse the retained original Q packed/scales witness and admitted native fused
   QKV callable. Run one operation with B=0 and one nonzero B at M1/2/6/64,
   matching the same represented BF16 X/A/B/G. Native base numerical evidence
   can be reused where its represented inputs and contract are unchanged;
   retain fresh LoRA dX/dA/dB. Compare native/candidate against FP32 products,
   separately reporting forward, base dX, total dX, dA and dB, including zeros
   and significant outliers. Reference stability remains a separate gate.
   Suggested initial cost bound: one root-leased5090, CPU one thread, host4GiB,
   GPU additional2GiB plus2GiB reserve, worker150s, external180s. No all-model
   load is needed. No source in this packet creates a permit or launch.
2. For any promising operation, declare relative-L2≤0.01 and elementwise
   `abs(candidate-reference)+FP32_oracle_uncertainty≤0.02*sum_abs_products+1e-5`
   before running; also bound oracle relative spread≤1e-4 and its elementwise
   spread≤`1e-4*sum_abs_products+1e-6`. These are the retained original Q gates,
   not a proof of final training quality. Apply the bounds to each significant
   dA/dB component and use exact zeros when the reference is structurally zero.
   M1024 and genuine full32768 operations require a separately bounded memory
   envelope; merely widening the source guard is not admission.
3. Complete the grouped resident owner's genuine layers56–59 operation, then
   all60 scheduling with15 forward and15 reverse backward group windows. Keep
   the native mask, absolute positions, decoder, nested checkpoints and LoRA
   identities. Test restored3-sentinel coverage before audit, with no CPU weight
   or activation storage. Independently verify native IR norm/RoPE/attention,
   head and LoRA forward plus represented-input VJPs. Reject a full-policy
   native-equivalence claim until those seams pass.
4. Bind a full policy through `learner-v1.py:bind`, use the original K6
   preparation and actor policy/behavior identities, then run one actual
   nonzero-variance group update. Require all220 gradients, genuine Adam state
   advancement, original adapter export/reload and fresh-process Adam/RNG/
   consumed-group restoration. Full32768 learner fit and16K+16K serving remain
   distinct capacity qualifications.
5. Measure complete original cycles after these prerequisites. Count actor
   inference, tools, grading, handoffs, teardown/load, learner backward,
   communication, Adam, export/reload and ordinary stalls. Learner MFU and
   whole-cycle useful MFU are separate. Reserve physicalGPU0–5 for controlled
   learner comparisons and excludeGPU6. The target25% useful MFU for600s and
   training-quality qualification remains incomplete.

The whole-cycle critical path is native serving and original requests → six
independent tool/grader episodes → bound complete K6/advantages → genuine
resident full-policy audit/forward/backward → one Adam update → export/reload →
fresh actor and learner restore. K6 is the reward group size; it does not imply
six concurrent32768 contexts. A flat utilization curve or short operation gain
does not establish any link's share or the full-cycle result.

## Verification receipts

Run `taskset -c 45 timeout 180s sh -c 'ulimit -v 1048576; python3
benchmarks/training_perf/research/grpo-fullcycle-large-default-20261011-proof-v1.py'`
from the workspace. The proof checks the generalized inverse AST, direct-native
output identity, scalar input finite differences64 coordinates, original LoRA
finite differences13 coordinates, dtype/row/byte/version/stream guard negatives,
private selected-score namespace and forward/backward scope ordering. Fakes
model the semantic seam only; they do not implement CUDA autograd or BF16
rounding. Both executable default paths print default-off status.

The final `CPU-proof-v1.json` is a retained passing report. The initial proof
failed because its fake admission function compiler-folded two strings into a
tuple. `CPU-proof-failure-v1.json` retains that failure; the fake was corrected
to match the original independent registry/review constants. No candidate
admission rule was relaxed and no GPU experiment failed in this preparation.
