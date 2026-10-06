# LEARNERSUFFIXV2 independent CPU prelaunch review

**Verdict: exact-byte CPU prelaunch package PASS; live GPU admission remains with the parent.** This is a no-update, six-rank learner diagnostic. The V1 execution stopped after A and B on a selected-worker anomaly, leaving no numerical discriminator result (`reports/learner_suffix_v1_terminal_review.md`). V2 preserves that question and adds durable scores plus a tightly bounded anomaly requery. No V2 GPU or Docker action occurred in this review.

## Exact bytes reviewed

| Artifact | SHA256 |
| --- | --- |
| `adapters/learner_suffix_discriminator_v2.py` | `5bcfa6f1caa634fb7408f96d73d0cbf78787c59f72e8b9600bb91ce7add8d8ed` |
| `tests/test_learner_suffix_discriminator_v2.py` | `d8985dd3bf6c98d28ab332963582ccede738946b14ab3f373998e950d1802043` |
| `orchestration/learner_suffix_v2_monitor.py` | `a3b7f1496bfb7f8a9f5d89c12c909d6fad4fdfc70827d4d23b3fc4e680652b04` |
| `tests/test_learner_suffix_v2_monitor.py` | `0563f99a5c54bb41b2ff100a5e06641bedd9f5c67b272e04475e8d3ce5cf6ded` |
| `experiments/LEARNERSUFFIXV2/manifest.json` | `a094459d1fec9e0b243f7d1941b227feacdc28d43a129267fe19efba6d01717e` |
| `experiments/LEARNERSUFFIXV2/launch_manifest.json` | `c2b441a63186b6ca43c72dc6d8caaf0f2acb354e5688513510a4a9c4da213290` |
| `experiments/LEARNERSUFFIXV2/external_controls_plan.json` | `4007e9920672186fa19357bfcc3f637786558d0bd33385c2b82b8e7e5807d65f` |

Commands run from `/home/kd/Desktop/proj/gemma_swe`:

```text
diff -u grpo_workstation_lab/adapters/learner_suffix_discriminator_v1.py grpo_workstation_lab/adapters/learner_suffix_discriminator_v2.py
diff -u grpo_workstation_lab/orchestration/learner_suffix_v1_monitor.py grpo_workstation_lab/orchestration/learner_suffix_v2_monitor.py
sha256sum grpo_workstation_lab/adapters/learner_suffix_discriminator_v2.py grpo_workstation_lab/tests/test_learner_suffix_discriminator_v2.py grpo_workstation_lab/orchestration/learner_suffix_v2_monitor.py grpo_workstation_lab/tests/test_learner_suffix_v2_monitor.py grpo_workstation_lab/experiments/LEARNERSUFFIXV2/manifest.json grpo_workstation_lab/experiments/LEARNERSUFFIXV2/launch_manifest.json grpo_workstation_lab/experiments/LEARNERSUFFIXV2/external_controls_plan.json
timeout 90s /home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_learner_suffix_discriminator_v1.py grpo_workstation_lab/tests/test_learner_suffix_discriminator_v2.py grpo_workstation_lab/tests/test_learner_suffix_v1_monitor.py grpo_workstation_lab/tests/test_learner_suffix_v2_monitor.py
/usr/bin/python3 -m py_compile grpo_workstation_lab/orchestration/learner_suffix_v2_monitor.py grpo_workstation_lab/adapters/learner_suffix_discriminator_v2.py
timeout 15s /usr/bin/python3 grpo_workstation_lab/orchestration/learner_suffix_v2_monitor.py --preflight
```

Result: **53 focused tests passed in 2.57 seconds**; syntax compilation passed; monitor preflight returned `ready: grpo-lab-learnersuffixv2.service` with exit 0. The preflight verifies all nine manifest source pins. The V1/V2 diff and frozen-variant test show the same task #5 inputs, four variant hashes, lengths, model/scoring path, thresholds and no optimizer.

## Findings

- **Frozen calculation preserved.** The V1/V2 adapter diff leaves `plan`, `compare`, `mask_capture`, the six-rank QAT FSDP2 model setup, zero rank-32 alpha-64 q/v LoRA, math-SDPA scoring, physical reserve/allocator gates and no-update result semantics unchanged. A has 1,394 IDs; B and B-repeat have 1,485 original IDs; C retains the first 1,394 and replaces the following 91 IDs with token 100. All four passes score the same 92 original action positions. The V2 test recomputes exact variant hashes and compares V1/V2 decisions. The unchanged 2e-5 repeat, 0.02 mean and 0.10 max gates still require a complete four-phase result before a branch can be interpreted.
- **Completed scores are durable and bound.** After each no-grad forward, the adapter requires 92 finite Python scalars and writes `phase_scores_rank_{rank}_{label}.json` create-only, fsyncing file and directory before publishing the phase marker. The marker rereads and binds score hash, variant hash, manifest, rank, UUID, PID/start tick and InvocationID. A score write failure makes no marker; a marker write failure leaves the completed scores available for diagnosis. The final monitor validates each score file's size, all 92 finite values, canonical hash, exact worker/manifest/variant/invocation identity and timestamp before its marker, both during progress checks and in terminal result validation. Score-only partial phases are explicitly incomplete. CPU tests cover missing/corrupt/misbound score files and the terminal requirement for all four files on every rank.
- **Selected-worker anomaly handling is fail-closed in the reviewed CPU paths.** The monitor saves bounded raw query output, offending UUID/PID/line, branch and available `/proc` cgroup/start evidence. Only an already-bound PID that vanished from `/proc`, or an identical duplicated bound row, may trigger one immediate second query; the same exact unit identity is rechecked around it. Continued execution requires all six original UUID/PID/start/cgroup tuples. Foreign/new PID, changed start, malformed row, simultaneous foreign evidence, missing worker on retry, receipt-write failure and changed unit identity reject or stop the exact owned unit. Recovery retains existing phase/deadline clocks. CPU fakes exercise those branches, including a failed second six-worker reattestation. They do not establish the outcome of a live NVML query.

## Conditions before any GPU admission

The reviewed monitor now pins adapter SHA `5bcfa6f1...`, and its preflight verifies the manifest's nine source pins, exact launch/control hashes and commands, monitor/test/lease/telemetry pins, 600-second load progress, 120-second per-forward progress and 1,800-second hard cap. The frozen plan requests physical GPUs 0–5 only, one worker per UUID, no Docker, `MemorySwapMax=0`, a 2-GiB physical free reserve, five-second telemetry and exact-unit stop. CPU preflight is an identity and file check, not a resource lease. Only the parent may freshly reconcile live jobs, verify hardware/headroom and admit the exclusive six-GPU run, then retain launch/outer-invocation/monitor/telemetry receipts for terminal audit. If any reviewed byte or control changes, this exact-byte pass expires. Full A/B/B-repeat/C scores and terminal six-rank reports would answer the diagnostic; partial A/B evidence cannot, and no branch repairs v3 parity or qualifies a real optimizer, compaction, or the 32,768-input plus 32,768-output target.

No frozen V1 file, implementation file, shared scheduler state, GPU, Docker or service was modified by this review.
