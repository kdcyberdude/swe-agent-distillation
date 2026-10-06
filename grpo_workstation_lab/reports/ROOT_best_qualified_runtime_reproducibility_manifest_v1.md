# Best qualified runtime and P6 reproduction record

This is an archive and prospective command template. It changes no defaults or sources and launches no work. [Machine-readable record](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_best_qualified_runtime_reproducibility_manifest_v1.json) contains the six iterations' 18 exact admitted manifest commands, original P6 parent/child commands, source-bound optimized manifest, and proof hashes. Existing exact-once run IDs are consumed.

## Checkpoint and original training

P6 lives at [updated](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated). It is `native-p6` / `gemma4-resum-native-p6`, from six iterations with six fresh rollouts each on canonical #5 `fastapi_14301`. Each complete group made one actual update, export and all-six fresh resume. [Training state](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated/training_state.json) reports six updates; the historical pending-fresh text remains immutable and is superseded by the saved final fresh proof.

- Frozen Gemma4 31B QAT W4A16; BF16 q/v LoRA, rank 32, alpha 64, dropout 0.
- AdamW lr `1e-5`; clip epsilon `0.2`; gradient clip `1`; KL `0`; group population-standard-deviation advantages.
- Combined input/output ceiling `32768`; compaction-aware interval/policy-token objective; original factory 25 and V8 attention.
- Adapter parameter SHA: `a0d7c75af0326f525058cd274e8b3da838bb87b3199f9439b5ad3146744b1f4c`. Payload digests were reused from the actual export metadata, not rehashed here.
- Final original P6 fresh resume: all six ranks restored adapter, AdamW and RNG; original full **1566 tokens / 264 actions**, zero additional steps. The speed diagnostic's **1597 / 295** restore is a different saved input.

## Comparable controlled speed

All three use the same genuine P4/AdamW4/RNG checkpoint and group 5: 140 calls, 48,238 actions, 24 padded rounds per rank and maximum length 8,534. All **43,827,200** named preclip gradient values and same-rank post-step adapter/AdamW/RNG pass exact comparison. These are one-step diagnostics with their own export and original fresh restore; they did not replace P6 or generate new rollouts.

| Saved profile | Full charged seconds | Reduction from 8,240.729 s |
| --- | ---: | ---: |
| Eight streams + async allocator + shared frozen storage/MLP cache | **≤2,592.828** | **≥68.5364%** |
| Eight async + outer-checkpoint MLP bypass | 2,893.007 | 64.8938% |
| All32 streams + mixed connections + outer MLP | 3,177.250 | 61.4445% |

The first is the lowest saved bound among these closed matched proofs, not a universal or steady-state optimum. Its start precedes the actual parent invocation and conservatively includes planning/dry checks. The saved parent-argv receipt contains unresolved `ROOT_FILL_FINAL_PACKET_SHA` and has no exact invocation-start clock. [The concrete admitted manifest](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATECURRENTEIGHTASYNC1/manifest.json) binds the actual environment, release/coordinator/child argv and full source map. [The closed correctness/timing qualification](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_eight_async_cycle_qualification_v1.json) remains valid; the archival placeholder is explicitly preserved in the JSON. Full charged time includes admission, backing setup/release, update/export, phase gaps, original fresh restoration and closure IO. It is not a rollout, serving or pure-kernel speed result.

Short-profile eligibility is **≤8,767 tokens**. Longer/unqualified inputs take the whole original parent/worker path before optimized setup. [Original full 32,768 backward](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_factory25_fullmodel32768_backward_verified_v1.json) is earned; the new short profile has no fast32k admission.

## Existing original P6 restore command

This uses the existing generic original-factory restore parent. Replace the quoted ID placeholder with an **unused** `RESUMNATIVEK6RESTOREV6` ID followed by 1–32 uppercase letters/digits. The saved checkpoint and review SHAs remain exact. ROOT must still run the existing source/model/state, UUID, resource, lease and fixed-port `29803` gates. This template was not executed.

```sh
/usr/bin/python3 \
  /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/launch_resum_native_K6_restore_parent_v3.py \
  --execute \
  --id '<USER_UNUSED_RESUMNATIVEK6RESTOREV6_SUFFIX_ID>' \
  --update /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated \
  --parent-packet-sha 8a8c10a7535f52866433286027382ece03894cf07b602545dc78c28e09db73dc \
  --restore-review /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/resum_native_K6_V6_restore_v1_independent_source_review.json \
  --restore-review-sha 9875992770071344196d5466ac31fc45a06c4d46461a1df9a420b3fcf55465b5 \
  --V6-review /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/PP1_three_actor_K6_v1_independent_source_review.json \
  --V6-review-sha 7156f7c4889b629d4aacba15151bd4d0a6f68c40500a10871aace3b0ee3ddbb2 \
  --first-cycle /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json \
  --first-cycle-sha 5aaf608883fd2cebadec3284134eb505bd5fd36bf6f330506c49dc50c18d7ace
```

## Existing original training/update/export command

The existing V4 parent accepts an unused alphanumeric `RESUMNATIVEK6UPDATE`-prefixed ID and performs the original update and export together. The JSON provides its complete command template with current/next policy, exact checkpoint, **new fresh K6** group/provenance and matching independent native-current values as placeholders. It does not authorize reusing historical groups or another P6 update. Port `29798` remains source-fixed. Original update and restore parents without arguments provide the existing held dry path; no generic runner was added.

The optimized eight parent hard-binds its consumed diagnostic ID. A prospective optimized repeat therefore needs a separately source-bound namespace successor/admission preserving all raw/state/native/fresh/clock gates. The concrete archived manifest is reproducible evidence; the existing fixed parent is not an arbitrary-ID production interface.

## Method and recommendation

Native packed Marlin forward uses a disclosed dense-effective-BF16 input VJP/STE, local norm derivative surrogate and explicit selected-logprob learner VJP. Exact native Marlin backward and an identical paper-scale setup are not claimed. The native CURRENT all-action audit guards update values.

Internal validation gave **BASE 0/4, P6 0/4**; prospectively frozen internal TEST #84 `fastapi_14978`, two seeds, gave **0/2 each** with zero retries. This is an honest negative result, not evidence of external generalization or universal prior non-exposure. Keep **BASE** as the quality recommendation and preserve P6 for research. Keep the slower optional MLP megakernel default OFF and retain the original long path. No patched-P2P benefit, optimized32k production admission, 90% full-model hardware target or 100% utilization is claimed. Pending assigned-preparation/GPUdense work is excluded from this snapshot's best-qualified ranking.
