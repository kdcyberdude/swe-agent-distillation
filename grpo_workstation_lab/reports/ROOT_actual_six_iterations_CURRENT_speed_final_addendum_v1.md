# Verified training and speed result

## Completed

- Six training iterations with six independently reset task rollouts per iteration: **36 fresh rollouts**, six updates, final [P6 checkpoint](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated).
- An actual full-model backward with **32,768 combined input/output tokens** passed on all six training GPUs using the original capacity-qualified implementation.
- Matched nonzero P4/group5 benchmark: **8,240.729 → 2,918.557 seconds**, or **64.58375% less elapsed time**. Both arms include setup, backward, one update, export, backing/lease closure, and a genuinely fresh original-factory resume. [Closed result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_FAST2_shared_host_MLP_stream_cycle_qualification_v1.json).
- All six ranks' **43,827,200 named unclipped gradient values** match byte-for-byte in FP32 and BF16. Loss/forward/packed/state checks pass beforeStep. Updated adapter and AdamW/RNG state match, and original full fresh call 1,597 tokens/295 actions restores correctly.

## Scope

This speed result uses the unchanged captured training group5: 140 real calls, 48,238 action tokens, maximum combined call length8,534, nonzero P4 adapter and AdamW4. It verifies the fast path on this workload; it does not establish a new fast32k path, all future CURRENT workloads, or50% savings for serving plus rollout collection. Long/unsupported workloads retain the original implementation. The controlled Step5 artifact is diagnostic; it does not replace the six-iteration P6 checkpoint or advance campaign counters.

Native quantized frozen forward is retained, with a dense BF16 input-gradient/STE and norm surrogate. This is a disclosed engineering adaptation, with no claim to reproduce the paper's training scale or quality gains. The completed internal paired evaluation is BASE0/4 versus P60/4: no measured improvement on its two task clusters; prior development exposure is retained in the report. [Original cost/quality report](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_six_cycle_reproduction_cost_quality_v1.md).

The persistent MLP megakernel was implemented and checked but slower, so it remains disabled. Shared frozen host storage, lazy MLP reuse and four stable attention streams earned the speed result. Patched-P2P empirical benefit remains unknown because the approved maintenance window is still pending.

## Reproduction artifacts

- [Six-iteration proof](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_prespecified_TRAIN5_six_K6_iterations_complete_v1.json)
- [Actual32k backward proof](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_factory25_fullmodel32768_backward_verified_v1.json)
- [Complete HTTP token/time accounting](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_six_training_groups_HTTP_token_cost_projection_v1.json)
- [Matched baseline recipe](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_CURRENT_baseline_update_fresh_controller_recipe_v1.json)
- [Matched candidate recipe](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_CURRENT_candidate_FAST2_update_fresh_controller_recipe_v1.json)
- [Exact workload operation/traffic audit](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_CURRENT_operation_and_compulsory_traffic_source_audit_v1.md)
- [Machine-readable addendum and source hashes](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_six_iterations_CURRENT_speed_final_addendum_v1.json)

All existing failed startup and prelaunch receipts remain preserved. The working candidate retains the original numerical source690 map; repairs were confined to Python environment, packet protocol and audit receipt binding. ROOT worker, backing and lease owners ended naturally before synthetic hardware calibration.
