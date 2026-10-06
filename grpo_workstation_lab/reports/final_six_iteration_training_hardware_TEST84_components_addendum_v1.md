# Engineering, physics and TEST84 addendum

This supplements the [sealed six-iteration handoff](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/final_six_iteration_training_hardware_reproduction_handoff_v1.md). Overall **goal_complete=false; status active**. The approval-review question remains pending. This report changes no goal, STATUS, PLAN, checkpoint or launch state.

## Prospective internal TEST84

The frozen test used **#84 `fastapi_14978`**, one internal task incident and two paired seeds, with four retained outcomes: **BASE 0/2, P6 0/2; both paired deltas 0; zero retries**. All four attempts completed with strict current-policy checks. This adds no demonstrated quality gain or pristine external reproduction claim. Keep **unchanged BASE** as the quality recommendation; preserve P6 as the verified research checkpoint. [Frozen plan](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/prospective_internal_TEST84_BASE_P6_plan_v1.json), [actual outcomes](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/PAIRTEST84FINALBOOT3A/result.json).

The capture recorded **26,346 action tokens, 7 compactions, 103 HTTP calls and 578,878 HTTP tokens**, taking **782.333973664 s**. Exact closed actor reservations total **1.8768691722 card-hours**, separately from the earlier training/evaluation ledger. Reservation time includes startup and closure; it is not active GPU time or energy. [Usage and cost](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_TEST84_HTTP_usage_cost_projection_v1.json), [natural closure](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_TEST84_actual_natural_capture_and_exact_owned_closure_execution_v1.json).

## Attention components

Each result is one B/C/B triplet per shape, sequence length 8,767, with original head4/query1024 math and strict COMMON controls.

| Experiment | Global reduction | Local reduction | Candidate peak reserved, global/local |
| --- | ---: | ---: | ---: |
| All six GPUs, four→eight streams, cudaMallocAsync | 41.06093% | 25.49395% | 3.4375 / 1.59375 GiB |
| GPU5, four streams with CUDA KV accumulation, native allocator | 2.42185% | 2.80190% | 3.87305 / 1.85156 GiB |

**The timer scopes differ.** The async percentages use the six-card covering span from immediately before to after the helper, including initial input H2D, forward and backward. They are not backward-only or complete-cycle ratios. All 192 same-allocator raw comparisons and 144 saved cross-allocator tensor hashes matched; every card passed the component's original 4 GiB gate. [Closed async readout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_eight_stream_cudaMallocAsync_actual_component_readout_v1.json).

GPUKV percentages use recorded backward wall time against the mean of its two four-stream baselines; initial input H2D and result inspection are excluded. All 16 same-run raw comparisons and 24 saved hashes matched. Local baseline drift was −2.27247%, so the small saving has no repeat-based confidence estimate. Modeled KV-copy bytes fell 90.39%/48.28%; these are shape counts, not measured PCIe traffic. The two experiments are not a matched comparison to each other. [Closed GPUKV readout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_four_stream_GPU_KV_actual_component_readout_v1.json).

Both candidates remain **default OFF**. Component memory/equality does not admit full-model gradients, Step/export/resume, production or optimized 32k.

## Physics target and remaining scope

The existing attention trace showed four CTAs per backward launch and up to eight overlapping launches: at most 32 CTAs, hence at most 32 SMs for that kernel set, versus 170/128 SMs on these 5090/4090 cards. This is not measured whole-GPU occupancy; 100% NVML activity does not establish full useful compute. [Storage/physics evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_eight_stream_fixed_six_storage_and_physics_addendum_v1.md).

Retain the engineering target **≥90% of the same card/shape/layout/mode/concurrency calibrated reference**, with exact numerical and resource gates. A universal full-cycle physical optimum, optimized 32k, pristine external reproduction, production promotion and patched-P2P benefit remain unqualified. The original scoped six-cycle/36-rollout and 64.58% matched-cycle proofs remain as recorded in the handoff. [Calibrated targets](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_FIRST_PRINCIPLES_and_actual_calibrated_targets_v1.md), [SHA-bound addendum inputs](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/final_six_iteration_training_hardware_TEST84_components_addendum_v1.json).
