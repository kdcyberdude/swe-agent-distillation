# Verified training and parallel GPU result

The three requested engineering milestones are verified on three RTX 5090 and three RTX 4090 GPUs.

| Requirement | Verified result |
|---|---|
| Training works | Original full-model 32,768-token backward; strict update, export, adapter synchronization and fresh optimizer/RNG restoration |
| At least 50% less elapsed time | Best saved matched update/export/resume: **at most 2,592.83s versus 8,240.73s**, at least **68.54% less time** |
| Six iterations, six rollouts each | **36 independently reset rollouts and six genuine updates**, final P6 checkpoint |

The speed benchmark uses the same captured P4/group5 workload. It does not measure rollout collection or serving speed. Native frozen W4A16 forward uses a disclosed dense BF16 input-gradient/STE and norm approximation; the paper's exact model, scale, derivative and quality gains are not claimed.

## Resource scheduling changes

Update/export, resource closure, original all-six fresh resume and strict comparison run in one automatic chain. The next six-GPU preparation job and CPU cost readers were prepared during GPU training and automatically started from closed proofs. Focused source checks and independent report review ran alongside GPU work.

The new distributed startup completed a full training/export/original-resume comparison in **3,474.81s**, **57.83% less** than the same 8,240.73s baseline. Its original clock includes failed startup, repairs, hardware calibration and the final controller metadata repair. Both GPU phases passed; final assembly corrected an update-closure field name without rerunning either phase.

A subsequent standalone experiment used all six GPUs for decompression and six CPU threads for sealed byte checks. Preparation and verification fell from **102.2679s to 41.4762s**, **59.44% less**. All 890 original tensor outputs and layouts matched; memory, alias, seal and natural-release gates passed. Fully charged component control fell from 107.4626s to 45.4665s. This joint experiment does not isolate each change and has not been integrated into training.

Earlier GPU idle gaps included CPU loading and delayed handoffs. The cold original restore used about 19 CPU cores in a measured two-second interval. GPU activity snapshots are not tensor-core efficiency or sustained utilization. All queued GPU work has now finished; the owners and leases have closed.

## Checkpoint, quality and recommendation

[P6 checkpoint](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated) contains six updates. [Reproduction guide](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_best_qualified_runtime_reproducibility_manifest_v1.md) provides archived exact commands and existing original-factory templates for unused IDs. Fixed optimized diagnostic IDs remain consumed.

Internal validation was BASE **0/4**, P6 **0/4**; the prospectively frozen internal TEST84 was **0/2 each**. No heldout quality improvement is shown. Keep BASE as the quality default and P6 as a verified research checkpoint. Family exposure and safety limits remain explicit in the evidence report. No outcome-selected repeats were run.

Use the original capacity-qualified implementation for long or unsupported inputs. The short optimized profile is qualified through 8,767 tokens; original 32,768 backward remains verified. The optional persistent megakernel was slower and remains disabled. Patched-driver P2P benefit is unmeasured. Hardware references are attained rates and conditional envelopes, not a universal physical maximum.

## Saved evidence

- [Reviewed training, quality, cost and hardware report](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_final_training_runtime_resource_evidence_v1.md) and [independent scope review](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_final_training_runtime_resource_evidence_scope_independent_review_v1.json)
- [Latest full-cycle qualification](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_assigned_six_preparation_cycle_qualification_v2.json) and [closed cost ledger](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_CURRENT_assigned_six_preparation_actual_cost_CPU_v2.md)
- [GPU preparation comparison](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_shared_frozen_GPU_dense_component_cost_execution_v1.json)
- [Exact final proof index](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_final_verified_training_parallel_resource_handoff_v1.json)

Sampled update energy is not whole-cycle or host energy. Historical campaign reservation costs retain their saved bounds; missing timestamps, display baseline and unmeasured busy time have not been fabricated.
