# LEARNERBF16SHAPEV1 CPU implementation handoff

**Scope:** prospective six-rank, no-update learner diagnostic. No GPU, Docker, model load, or service was used in this implementation. The parent owns manifest, exact-unit monitor, admission, launch, terminal reconciliation and independent review.

## Frozen inputs and exact source bytes

| File | SHA256 |
| --- | --- |
| `adapters/learner_bf16_shape_v1.py` | `25ddcdb62575c6d006392f9731895818b73a79e08e1ec5d47a930c9d578763c5` |
| `tests/test_learner_bf16_shape_v1.py` | `20696ca3695b9fec7a6a872e468429123381925a2c01a7062aa42159878c64dc` |
| `configs/learner_bf16_shape_v1.json` (parent frozen) | `70d67d06ed7a8cb41d5ec65e9cd5f6e7e37c90e626ffcb28647ca603e7f6f4e7` |
| `experiments/LEARNERSUFFIXV2/result.json` (completed parent run) | `5129076d79da6b29d7c9e743ea79a624cfb0bb7ff4e173b31d3acf870b8f0b37` |

From the repository root, `timeout 60s /home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_learner_bf16_shape_v1.py` reported **9 passed in 0.07s**. `/usr/bin/python3 -m py_compile grpo_workstation_lab/adapters/learner_bf16_shape_v1.py` passed. Tests verify exact frozen A/B hashes and all six V2 baseline score/mask receipts, flag restoration including exception, create-only score-before-marker order, preservation of scores when marker writing fails, malformed score rejection, baseline/repeat decision order, 5090/4090 aggregation, and negative cases for each False-arm mask or single-rank repeat/interpretation gate.

## Mechanism and decision

The adapter imports V2's exact A/B ID plan, selected-score function and observed-mask hook; it uses the same local packed QAT base, zero rank-32 alpha-64 q/v LoRA, root FSDP2, math SDPA, final-logit-softcap and selected 92 original action positions. It also checks the archived input manifest's source hashes before loading. It performs five forwards in one loaded process per rank, ordered `true_A`, `true_B`, `false_A`, `false_B`, `false_B_repeat`. `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` is read back before and after every forward, and its initial value is restored in `finally`. The False B repeat is the same 1,485 IDs and tests noise in that arm. Mask rows are hashed per phase; the after-load receipt includes rank, UUID, PID/start tick, InvocationID and manifest hash for monitor binding.

Each completed forward writes 92 finite scores under a create-only, fsynced score receipt before a create-only phase marker. Receipts include manifest hash, invocation, worker PID/start tick, GPU UUID, variant hash, flag readback and score hash. A final per-rank report records torch, CUDA runtime, cuDNN, GPU name, flag values, peak allocator reservation, mask digests, A-minus-B arrays/maxima/means, and True-minus-False arrays. The flag effect compares signed A-minus-B differences at each action, including cases where the maximum magnitude stays unchanged but the sign or action index changes. Rank zero gathers all six score and signed A-minus-B arrays and reports cross-architecture raw-score gaps for the same A/B input and the A-minus-B gap, with within-architecture spread. It marks cross-rank interpretation allowed only when **every rank** passes True A/B reproduction against V2 at `2e-5` nat and exact observed-mask digests, False B-versus-repeat at `2e-5` nat, and False A/B/B-repeat mask equivalence to the corresponding True A/B masks. A mask mismatch also suppresses a per-rank flag-effect interpretation. The unchanged original action parity gate remains **0.02 mean / 0.10 maximum nat**, and this diagnostic never calls an optimizer.

A flag response would identify a possible contributor to the sequence-length score shift, not a specific GEMM or attention kernel. Even a smaller False-arm A/B gap cannot qualify v3 serving/learner parity or a real optimizer. Targeted layer hooks at action indices 45/58 are deliberately a separate experiment because adding hooks would modify this single-factor execution path.

## Parent-owned admission and stop gates

Repin `experiments/LEARNERBF16SHAPEV1/manifest.json` with `contract_sha256`, `baseline_result_sha256`, exact `source_sha256` map including this adapter and its imports, particularly the transitive `apv3_outlier_trace_v4.py` mask helper, frozen variant hashes, base/input/action/v3 hashes, `optimizer_steps_max: 0`, and an output directory with no prior phase/rank/result receipts. The adapter now requires this helper in the source map. Review manifest/monitor exact bytes independently. The prospective contract caps the exclusive physical GPUs 0–5 at **1,200 seconds**, 3,600 reserved 5090 GPU-seconds plus 3,600 reserved 4090 GPU-seconds, 2-GiB physical free reserve, six specified allocator caps, 16 CPU threads, 120-GiB estimated RAM plus 40-GiB reserve, zero cgroup swap, five-second telemetry, no Docker/ports, and excludes unrelated GPU6. The parent must freshly reconcile process/lease state and provide the exact owned unit/InvocationID. Monitor model load and each of five forward phases, zero swap, physical reserve, worker identity, and hard time cap; stop only the owned unit on a breached gate. Any interrupted run retains completed score receipts but is not a full result. Do not launch from this source alone.

**Implementation limit:** CPU tests validate orchestration logic, not GPU kernel behavior or real resource fit. The V2 baseline identity is pinned, but the parent must independently verify pinned code/manifests and inspect GPU telemetry/result receipts before interpreting values.
