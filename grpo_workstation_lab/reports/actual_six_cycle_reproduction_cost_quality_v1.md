# Actual ReSum-style reproduction: training, cost and quality

**Sealed evidence snapshot.** Six training iterations with six fresh rollouts each, six genuine optimizer updates, exact export/fresh-resume cycles, and final native P6 serving qualification are verified. Original full-model 32,768-token backward also passed. Final internal paired validation is complete: BASE **0/4**, P6 **0/4**, all four pair deltas **0**. The closed controlled BASE compute cycle achieved **60.9988% less charged elapsed time**, meeting the 50% target in that measured scope. **Genuine native CURRENT optimization readiness remains pending.** [Six-cycle completion](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_prespecified_TRAIN5_six_K6_iterations_complete_v1.json), [final paired terminal](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/PAIRINTERNALFINALBOOT3B/root_actual_natural_terminal_paired_internal_v1.json).

## Working training and checkpoint

The local implementation uses Gemma4 31B QAT W4A16, a frozen base, BF16 q/v LoRA rank 32/alpha 64, six FSDP ranks, K=6, learning rate `1e-5`, clipping `0.2`, gradient limit `1.0`, and KL coefficient `0`. Complete-group population-normalized rewards are broadcast across compaction intervals; the objective averages policy tokens within each nonempty interval and then averages intervals. Environmental observations are masked, and the original query and committed summary continue across compaction boundaries.

The backward contract retains native Marlin frozen-base forward and accepted dense effective BF16 input-VJP/STE and local norm-VJP finite-precision surrogates. Exact native backward and author-code identity remain unclaimed. This is a local engineering reproduction of the [ReSum method](https://arxiv.org/pdf/2509.13313), with model, task, compactor, K, learning-rate, training-budget and objective-interpretation adaptations documented in the [algorithm transfer map](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/resume_paper_algorithm_completion_map_v1.json).

Final checkpoint: [RESUMNATIVEK6UPDATE6/updated](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated), policy **native-p6**, alias **gemma4-resum-native-p6**. Six fresh processes restored adapter, AdamW update count 6 and RNG state exactly; exported-versus-restored scores matched on the full original first call, **1,566 tokens / 264 actions**, with zero additional optimizer steps. [Sixth resume proof](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_sixth_native_update_export_fresh_resume_v1.json).

Final BASE/P6 native serving checks passed 16 selected actions per arm. Mean/max absolute errors were approximately `8.32e-7 / 2.76e-6` and `5.98e-7 / 2.15e-6`, under unchanged `0.02 / 0.10` limits. These checks qualify their recorded selected-action serving scope. [Actual native warm proof](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_final_P6_actual_two_arm_native_warm_execution_v1.json), [P6 configuration](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_native_p6_post_export_configuration_snapshot_v1.json).

## Six original rollout groups

All training used canonical **#5 `fastapi_14301`**, six independent fresh resets per iteration, prescribed seeds, original failed outcomes retained, and **no retries**.

| Iteration | Six rewards | Agent calls | Prompt tokens | Policy action tokens | Intervals / compactions |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `1,1,0,1,0,0` | 144 | 675,504 | 61,527 | 13 / 7 |
| 2 | `1,1,1,1,1,0` | 144 | 747,149 | 61,663 | 12 / 6 |
| 3 | `1,0,0,0,0,0` | 144 | 682,244 | 47,230 | 12 / 6 |
| 4 | `1,0,1,0,0,0` | 144 | 694,258 | 60,525 | 13 / 7 |
| 5 | `0,0,0,1,1,1` | 140 | 667,739 | 48,238 | 12 / 6 |
| 6 | `0,0,0,1,1,0` | 144 | 695,671 | 64,294 | 12 / 6 |
| **Total** | **16 resolved / 20 failed** | **860** | **4,162,565** | **343,477** | **74 / 38** |

Group 5 contains one successful 20-call attempt; its other five attempts used 24 calls. Every group produced one actual global optimizer update and passed all six fresh-resume checks. Differently seeded training rewards do not establish a learning gain. [Original collection/export/resume links](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_prespecified_TRAIN5_six_K6_iterations_complete_v1.json).

The frozen compactor adds **38 HTTP calls**, **548,975 prompt + 5,793 completion = 554,768 tokens**. Agent and compactor together consumed **5,060,810 HTTP usage tokens** across **898** rows, all with usage and combined counts at most 32,768. Maximum agent/compactor combined counts were **9,896 / 18,513**. Prompt totals include repeated context/templates; compactor completions remain separate from the policy action denominator. [ROOT compact HTTP cost projection](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_six_training_groups_HTTP_token_cost_projection_v1.json).

| Iteration | Collection wall (s) | Maximum rank backward (s) | Maximum fresh-rank resume (s) |
| --- | ---: | ---: | ---: |
| 1 | 2,122.691 | 4,226.094 | 519.751 |
| 2 | 1,106.616 | 4,282.289 | 525.391 |
| 3 | 905.402 | 4,097.381 | 532.969 |
| 4 | 1,179.321 | 4,246.479 | 526.826 |
| 5 | 894.715 | 4,386.523 | 622.927 |
| 6 | 1,264.836 | 4,658.588 | 624.275 |

These are separate phase timers. Their respective sums are **7,473.581**, **25,897.354** and **3,352.138 seconds**; loading, preparation, native replay, export, coordination and failed launches are not comprehensively charged. Complete campaign elapsed time, energy and monetary cost remain unobserved. Different groups and serving configurations cannot provide a matched speed comparison.

## 32k capacity scope

The original six-rank factory25 full-model test passed **16,384 prompt + 16,384 action = 32,768 tokens**, finite adapter gradients, zero frozen-base gradients and unchanged sentinels, with zero optimizer steps. Maximum forward/backward time was **567.773 s**; maximum load-inclusive time **970.363 s**; owned host peak **145.731 GiB**. It qualifies that synthetic capacity gradient. The optimized shared/MLP/streams profile still lacks new full-32k admission. [Actual 32k backward](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_factory25_fullmodel32768_backward_verified_v1.json).

Serving also passed one forced balanced 16,384+16,384 request on a single 5090 (**315.551 s**) and in the original PP3 configuration (**320.098 s**). Both use ignore-EOS forced length; their scope is the recorded capacity request. All prompt/output splits, density parity, training admission and task quality remain outside those capacity proofs. [Single-5090 capacity](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/SINGLE5090CAPACITYBALANCEDP1/capacity_result.json), [original PP3 capacity](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/qatservicev8_resum32kcombined5_independent_terminal_qualification_v1.json).

## Final paired quality

| Canonical task | Seed | BASE | Final P6 | Pair delta |
| --- | ---: | ---: | ---: | ---: |
| #63 `fastapi_14360` | 2026100600 | 0 | 0 | 0 |
| #63 `fastapi_14360` | 2026100601 | 0 | 0 | 0 |
| #1 `rich_3471` | 2026100600 | 0 | 0 | 0 |
| #1 `rich_3471` | 2026100601 | 0 | 0 | 0 |

All **eight** attempts completed with strict CURRENT checks and verified cleanup; all unresolved outcomes remain failures. Their original metadata records **178 agent calls, 125,949 policy action tokens and 11 compactions**. There were zero retries. Original attempts 0 and 2 were recovered without regeneration after the collector failure; their separate episode durations **771.355 / 776.054 s** remain recorded. BOOT3B continuation wall time was **2,137.365 s**. The earlier failed collector's complete wall time was not provided; overlapping saved episode durations cannot reconstruct it. [All eight outcomes](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/PAIRINTERNALFINALBOOT3B/result.json), [exact natural closure](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_final_paired_continuation_natural_closure_execution_v2.json).

This is a two-cluster internal validation with four matched task/seed pairs. Task #1 retains recorded development exposure. The measured result shows **no quality gain**; it supports no external generalization claim.

## Utilization and speed work

The previously closed shared-host + MLP-cache full matched cycle used **4,849.390 s versus 7,743.943 s**, **37.3701% less charged elapsed time** with common setup **1.695 s** charged to each arm, and original full144 gradient/objective/update/export/fresh-resume checks. Scope: initial BASE_seed7, maximum 8,767 combined tokens and 2,032 actions. [Matched qualification](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_BASE_shared_host_MLP_cycle_qualification_v1.json).

Fixed four stable streams now pass one strict original global/local 8,767-token B/C/B component each, with identical FW/dQ/dK/dV bytes, 72 ordered inner calls and all four streams fenced/cleared. Mean-baseline versus candidate FW+BW times were **9.983 → 2.781 s** globally (**72.15% less**) and **2.257 → 0.775 s** locally (**65.68% less**). Actual occupancy and a candidate kernel-overlap trace were not measured. Full matched six-rank integration `RESUMBASESHAREDMLPSTREAM1` subsequently passed and closed: **3,019.194 s versus 7,743.943 s**, with **1.694644623 s** common setup charged to each arm, ratio **0.3900116132**, or **60.9988% less elapsed time**. All original144 unclipped gradients, losses, norms, forward results and240 buffers matched exactly; one real diagnostic step/export and all six fresh resumes passed (1,561 tokens /259 actions). All ranks drained56,640–69,120 eligible inner calls, restored all61 original configurations, and fenced/cleared their four streams. [Closed full-cycle qualification](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_BASE_shared_host_MLP_stream_cycle_qualification_v1.json). [Closed component results and limits](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_four_stable_streams_global_local8767_actual_component_readout_v2.json).

The timing scope is **controlled strict COMMON initial BASE_seed7, maximum8,767 combined /2,032 action tokens**. Setup/backing creation, learner gradient/objective/step/export, exact fresh resume, release and completion IO are charged. Serving synchronization and fresh rollout collection are outside this timer. An additional audit matches all144 reported losses and110 post-step A exports, with220 baseline A-gradient variants zero, yet genuine native P1 and controlled BASE gradient norms differ (**1.2555698 /1.2339900**). Historical native deterministic flags were not persisted; the cause remains unisolated. The measured saving therefore establishes the controlled profile; faster execution of the six actual native campaign updates and nonzero CURRENT admission remain unverified. [Semantic audit](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/historical_BASE_diagnostic_vs_genuine_native_P1_semantic_audit_v1.json), [ROOT post-step A witness](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_native_P1_vs_matched_BASE_post_step_A_witness_v2.json).

The implemented optional persistent MLP producer-pair megakernel passed actual strict original FW/input-gradient bytes. Charged candidate total **0.457451 s** exceeded baseline **0.333637 / 0.183441 s**, including compile/first-launch/counter overhead. It remains **default off**. [Actual megakernel result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/MLPPAIRMEGAKERNELACTUAL5090V4/rank_0_result.json).

The three source-pinned research studies found concrete transfer limits:

| Study | Relevant scope / current limit |
| --- | --- |
| [Hoid](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/megakernels_actual_workload_transfer_research_v1.md) | Qwen3-4B BF16 TP1/H200 decode; useful scheduling ideas, no Gemma W4 autograd/LoRA/FSDP qualification |
| [AutoMegaKernel](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/AutoMegaKernel_Gemma_W4_backward_compatibility_CPU_note_v1.json) | Decode graph/schedule IR; published INT8 throughput cannot estimate this training path |
| [mKernel](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/mKernel_Gemma_W4_FSDP_compatibility_CPU_note_v1.json) | Datacenter Blackwell/Hopper and fabric/shared-memory requirements; consumer sm120/sm89 and current FSDP path unqualified |

## Separate patched-P2P investigation

Stock 595.58.03 empirical tests found direct CUDA P2P unsupported for 5090/5090, 4090/4090 and mixed pairs: **zero correctness passes, three waivers**. Six-rank NCCL default and P2P-disabled controls both passed 1,008 synthetic BF16 rank checks and used SHM transport. Stock timing cannot establish patched-driver value. [Actual stock results](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_actual_stock_empirical_readout_v1.json).

Exact 595 P2P-only commit `08b4e9b50253652a4beb784215fc045248d2eb1d` built offline for the installed kernel; it was never installed or loaded. All seven GPU IOMMU groups are translated DMA-FQ. A qualifying patch test requires approved all-client maintenance, effective IOMMU mode qualification and same-mode stock/patched/stock controls; current signing is not the blocker. Patched project benefit remains empirically unverified. [Offline candidate](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_exact595_offline_candidate_and_rollback_readiness_v1.json), [maintenance readiness](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_IOMMU_maintenance_readiness_addendum_v1.json).

## Recorded working commands and evidence

Successful original commands are preserved in the [sixth update launch](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/FRESHHEADPP1THREEFASTAPI5ITER6/root_original_update6_launch_execution_v1.json), [six-rank update manifest](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/manifest.json), [fresh P6 parent launch](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/root_original_fresh_P6_launch_execution_v1.json) and [fresh six-rank restore manifest](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6RESTOREV6P6/manifest.json). Their exact argv and evidence digests are copied into the [JSON report](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_six_cycle_reproduction_cost_quality_v1.json). Existing IDs and consumed inputs remain immutable; further runs require fresh namespaces and original admission/resource gates.

This report synthesizes saved metadata and ROOT-earned tensor closures. No model/checkpoint or raw tensor payload was read or rehashed for the report. Completed evidence fields are sealed. Retain the working original CURRENT training path while ROOT prepares the real V6/nonzero-CURRENT/nonempty-AdamW matched proof. Optimized full32k and production admission remain pending; preserve original long-context fallback.
