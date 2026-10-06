# LEARNERBF16SHAPEV1 independent repair rereview

**Verdict: PASS the three previously identified adapter/manifest blockers on these exact bytes. GPU admission remains pending independent exact-unit monitor/control review and fresh resource reconciliation.** I ran only CPU/read-only checks, wrote this review, and did not launch a GPU, Docker, service, or optimizer job. No phase, rank, or result receipt exists in the experiment directory at review time.

## Exact scope and evidence

| Artifact | SHA256 |
| --- | --- |
| `adapters/learner_bf16_shape_v1.py` | `25ddcdb62575c6d006392f9731895818b73a79e08e1ec5d47a930c9d578763c5` |
| `tests/test_learner_bf16_shape_v1.py` | `20696ca3695b9fec7a6a872e468429123381925a2c01a7062aa42159878c64dc` |
| `configs/learner_bf16_shape_v1.json` | `70d67d06ed7a8cb41d5ec65e9cd5f6e7e37c90e626ffcb28647ca603e7f6f4e7` |
| `experiments/LEARNERBF16SHAPEV1/manifest.json` | `0eefc365b2d0b82f4daa057e9582d5d528cee4fd1ab5260bfc15ebf97e75e585` |
| `experiments/LEARNERBF16SHAPEV1/launch_manifest.json` | `9f58030c76052b92974ae9910799d00526c4aaa17cda9cf33416f511f7deeb19` |
| transitive `adapters/apv3_outlier_trace_v4.py` | `e9a42f5c654c6beb5558d4ca9674f828b64928f0d32ce502054407846eb03eeb` |
| frozen V2 `experiments/LEARNERSUFFIXV2/result.json` | `5129076d79da6b29d7c9e743ea79a624cfb0bb7ff4e173b31d3acf870b8f0b37` |

Commands from project root: `timeout 60s /home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_learner_bf16_shape_v1.py` returned **9 passed in 0.07 s**; `/usr/bin/python3 -m py_compile grpo_workstation_lab/adapters/learner_bf16_shape_v1.py` passed. A CPU call to `learner_bf16_shape_v1.validate_manifest()` validated all ten manifest source hashes and the archived task/action/base identities. A separate `hashlib.sha256` check found the launch manifest's `controlled_manifest_sha256` equal to the current controlled manifest hash. `rg --files grpo_workstation_lab/experiments/LEARNERBF16SHAPEV1` listed only `manifest.json` and `launch_manifest.json`.

## Repairs verified

1. **Repeat gate closed.** `interpretation_permission()` now requires all six `baseline_reproduced`, all six `false_repeat_stable`, and all six `false_masks_match` values to be the Boolean `True` before setting `cross_rank_interpretation_allowed`. The run gathers the per-rank False-B versus False-B-repeat `<=2e-5` result into this function. A new CPU test flips each condition in rank 4 and verifies both the corresponding all-rank flag and interpretation permission turn false. Cross-architecture arrays may still be saved diagnostically when interpretation is disallowed.
2. **Transitive mask helper pinned.** `validate_manifest()` now requires `apv3_outlier_trace_v4.py` in its runtime source set and verifies its SHA256. The revised manifest includes that source with the same hash as V2. All other checked source identities still match; the launch manifest points to the revised controlled manifest.
3. **False-arm mask gate closed.** `mask_relations()` compares True A/B to the V2 representative mask rows, False A/B to the corresponding True-arm digests, and False B-repeat to False B. The rank report records both relations; a mask mismatch changes its interpretation label and makes `cross_rank_interpretation_allowed` false. A new CPU test independently perturbs each False-arm digest and the True A digest and confirms rejection.

The probe otherwise retains the frozen True A/B, False A/B/B-repeat order, exact 1,394/1,485 IDs and 92 selected original actions, zero rank-32 alpha-64 q/v LoRA, packed QAT base, math SDPA, no-gradient forward, create-only fsynced score-before-marker receipts, flag readback/restoration, and zero optimizer steps. Its numerical result is still unknown. An eventual flag effect would be a possible contributor only; it cannot by itself reopen the v3 learner/actor parity gate, certify a real GRPO update, or satisfy the 65,536-token target. A null result would prune this flag only for the measured 92-score condition.

## Remaining launch conditions

The parent must review and pin the phase-aware exact-unit monitor, timeout/telemetry and zero-swap controls, and source snapshot; reconcile live leases, GPU UUIDs and memory headroom; then admit at most one bounded exclusive physical-GPU-0–5 run under the 1,200-second contract. GPU6 is unrelated and excluded. The launch manifest is a proposed command, not evidence of execution. My PASS here covers the repaired adapter and controlled/launch manifest linkage only.
