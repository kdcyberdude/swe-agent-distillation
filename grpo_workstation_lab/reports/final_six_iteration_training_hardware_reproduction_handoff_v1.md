# Six-iteration training and hardware handoff

## Verified result

The scoped engineering requirements are achieved: actual training works, six iterations with six fresh rollouts each completed, and a matched genuine training cycle took **64.58% less elapsed time**. The [independent completion audit](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/full_native_goal_completion_independent_CPU_audit_v2.json) supports this handoff. This is a local transfer of the referenced paper method to Gemma/SWE, with the implementation differences below.

- TRAIN **#5 `fastapi_14301`**: 36 independent resets, six mixed-reward groups, six genuine updates, no zero-variance skips; 860 agent calls, 343,477 real action tokens and 38 committed compactions.
- Every update exported and restored adapter, AdamW and RNG in six fresh processes, with original same-rank full-score checks and zero additional restore steps. Final P6 checks used the full 1,566-token/264-action first saved call.
- Original full-model **32,768 combined tokens** (16,384 prompt + 16,384 actions) backward passed on all six GPUs with finite adapter gradients, zero frozen gradients and unchanged sentinels. This was a synthetic zero-step capacity proof. Original balanced serving capacity also passed.

## Final checkpoint and method

Export: [RESUMNATIVEK6UPDATE6/updated](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated) — policy `native-p6`, serving alias `gemma4-resum-native-p6`, six completed updates. [Training state](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated/training_state.json), [adapter manifest](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated/adapter_manifest.json) and [adapter config](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/updated/adapter_config.json) are bound in the machine-readable handoff. Adapter canonical tensor SHA-256: `a0d7c75af0326f525058cd274e8b3da838bb87b3199f9439b5ad3146744b1f4c`. The exported file SHA and base identity are recorded separately; no payload was rehashed for this report.

Gemma4 31B QAT W4A16 frozen base; BF16 q/v LoRA rank32, alpha64, dropout0; AdamW learning rate1e-5 with original installed defaults otherwise; clip epsilon0.2, KL0, gradient clip1, group/world size6. The objective averages policy tokens within nonempty compaction intervals, then intervals; reward normalization uses the complete group's population standard deviation.

Forward uses native packed Marlin. The frozen-base input VJP/STE uses effective dense BF16 operands; norm derivatives retain the disclosed local finite-precision surrogate. Exact native Marlin backward is not claimed. Gemma/LoRA, six-rollout groups, frozen structured compactor and SWE grading differ from the paper's model, scale and summary training. See the [method/deviation record](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_six_cycle_reproduction_cost_quality_v1.json).

## Six-iteration record

All rows have six rollouts, one update and exact six-rank fresh restore. Durations below are distinct recorded phase measures; their sum is not whole-cycle elapsed.

| Iteration | Reward successes | Action tokens | Compactions | Collection s | Max backward s | Max fresh s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3/6 | 61,527 | 7 | 2122.7 | 4226.1 | 519.8 |
| 2 | 5/6 | 61,663 | 6 | 1106.6 | 4282.3 | 525.4 |
| 3 | 1/6 | 47,230 | 6 | 905.4 | 4097.4 | 533.0 |
| 4 | 2/6 | 60,525 | 7 | 1179.3 | 4246.5 | 526.8 |
| 5 | 3/6 | 48,238 | 6 | 894.7 | 4386.5 | 622.9 |
| 6 | 2/6 | 64,294 | 6 | 1264.8 | 4658.6 | 624.3 |

## Speed and hardware target

The [closed CURRENT qualification](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_FAST2_shared_host_MLP_stream_cycle_qualification_v1.json) compares genuine P4/AdamW4/RNG and original group5: 140 calls, 48,238 actions, max sequence8,534, original24 rounds. **Baseline8,240.729s → candidate2,918.557s (64.58375% less)** includes admission/setup, shared backing, update, export, natural closures and all-six original-factory fresh restore. All 43,827,200 named preclip gradient elements and post-step adapter/AdamW/RNG state matched exactly. This diagnostic Step5 preserves campaign P6; it establishes no serving, whole-campaign, all-CURRENT or changed-fast32k speed claim.

The [closed hardware report](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_FIRST_PRINCIPLES_and_actual_calibrated_targets_v1.md) derives conditional compute/traffic bounds and measures all six cards with corrected layouts. Acceptance target: **≥90% of the same GPU/shape/layout/mode/concurrency empirical reference**. Aggregate targets are approximately 798.847TFLOP/s for8192-square BF16, 570.089/785.231TFLOP/s for the two measured MLP VJPs, and112.145/95.629GB/s pinned H2D/D2H. These are per-operation targets; no universal numeric full-cycle physics minimum or runtime occupancy claim is inferred.

## Quality, cost and recommendation

Final internal paired evaluation on **#63 `fastapi_14360` / #1 `rich_3471`**, two seeds and eight outcomes: **BASE0/4, P60/4; all four paired deltas0**, no retries. Task#1 has recorded development exposure and broader lineage ambiguity remains. There is no demonstrated quality gain or blind external result. **Keep BASE for quality; preserve P6 as the verified research checkpoint.**

The [cost reconstruction](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_six_campaign_cost_reconstruction_v2.md) records21.417h from the first saved group1 registration/admission anchor through P6 fresh completion, and23.580h through final evaluation terminal. Training plus final evaluation used **1,087 HTTP calls /6,108,875 tokens**. Original per-card reservation unions total **88.472–93.867 card-hours**, with five missing lease-end bounds explicit; CURRENT diagnostics add19.952 card-hours separately. Lease bookkeeping intervals may lag process exit; they are not GPU busy time. Whole-development cost, sampled busy time and energy remain unknown; failures are separately disclosed.

Keep the optional megakernel **default OFF**: the actual byte-correct MLP hook was slower. Use the **entire unchanged original factory25 path** for long or otherwise unqualified inputs; do not inherit fast32k admission. No patched-P2P benefit was verified. The independent eight-stream experiment is outside this core handoff and supplies no claim here.

## Reproduction records

The [sealed JSON handoff](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/final_six_iteration_training_hardware_reproduction_handoff_v1.json) contains exact recorded argv and SHA-bound source maps for all six collector/update/fresh manifests, original32k capacity, final evaluation and matched CURRENT arms; it also copies the original P6 parent commands and links the CURRENT runtime/controller recipes. Entry points: [P6 update manifest](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6UPDATE6/manifest.json) and [P6 fresh manifest](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMNATIVEK6RESTOREV6P6/manifest.json).

These are historical reproduction records with consumed IDs and input digests. A new run needs a fresh namespace, source-bound admission and ROOT resource ownership. Parent and worker interpreter/PYTHONPATH boundaries are recorded; the controlled benchmark is not a generic production launch.
