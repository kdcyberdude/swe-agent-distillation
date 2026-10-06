# NATURAL17LEARNERREPLAY1 independent CPU prelaunch review

**Decision: BLOCK live launch.** The frozen capture, replay semantics, source pins and nine candidate CPU tests pass. The monitor can bind and attempt to stop a later same-name unit instead of the invocation returned by this lease. This review launched no GPU, Docker, systemd unit, model, or optimizer and changed no candidate file.

## Frozen material and checks

| Artifact | SHA256 |
| --- | --- |
| `adapters/natural17_learner_replay_v1.py` | `b7cb97d3d6b9f34dbb6c9127a8958c9b8ff682a464e2502a8da8909cff72b689` |
| `orchestration/natural17_learner_replay_monitor_v1.py` | `dddaf4d3e41aea5047ec0266f739589a94aaf4118407949ea5ad8dbe2d0f2c47` |
| `tests/test_natural17_learner_replay_v1.py` | `40ae0f28c7aa07cf5ef29c045516f7755a1bc1bb30548ce80803af41c0a9d24e` |
| `experiments/NATURAL17LEARNERREPLAY1/manifest.json` | `9c32dd0a1a6375fc85ab99ba35644a3a4d2a6756eb7af089e8cb4f9b85cd581a` |
| `experiments/NATURAL17LEARNERREPLAY1/external_controls_plan.json` | `9b4aa0002f9a181acc0431a602a98b708a4aad1476754efef880eaeaa64ca416` |

I independently rehashed **10/10** named NATURAL17 capture files, **6/6** code pins, **9/9** source pins and **4/4** external-control pins; all match. The manifest pins the prospective parity contract SHA256 `1cc160e353b3ce8c11d041deb7233940037a7174f2fc1de5b4c82c33dfa82bb3` and local packed-QAT base SHA256 `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`. The frozen NATURAL17 independent terminal review already rehashed the native/HTTP/worker and all-PP post join. The candidate binds those exact files, including the pre/post witness, request and response, tokenization body and natural join; it does not substitute the archived APV3 scores.

Direct CPU validation returned **1,302 prompt IDs, 183 generated IDs, 183 finite raw selected scores, 183 action-mask ones at positions 1302–1484, terminal token 50**, and one original system/user call with one bash tool schema. The pinned pre/post receipts identify three PP workers and the same QAT zero-adapter invocation. The manifest and replay source retain six GPU UUIDs, rank-32/alpha-64 q/v zero LoRA, frozen base, math SDPA, no optimizer step, and the per-rank frozen mean ≤0.02 nat/max ≤0.10 nat screen. The actual six-rank numeric result, backward, update and target-length capability remain unmeasured.

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_learner_replay_v1 -v` passed **9/9**. Candidate and monitor `--dry-run` both passed and reported the same manifest hash. These checks do not launch a learner or prove live memory headroom. The proposed 900-second service, 600-second load and 120-second forward stalls, 90-second stop, 22/20-GiB allocator caps, ≥2-GiB per-card reserve, 120+40-GiB host RAM and zero swap are configured limits or estimates, not measured outcomes for this candidate.

## Blocking ownership counterexample

The monitor reads `launch.json` and checks its argv/source pins, but never reads or binds the returned `systemd-run` invocation ID or the lease's launch identity. At `natural17_learner_replay_monitor_v1.py` lines 105–115 it ignores `launch["stderr"]`; at lines 141–145 it accepts the first active same-name unit's `InvocationID` and cgroup as owner. Its worker binding then records that invocation, and a pressure fault calls `stop_exact()` on it (lines 155–175). `stop_exact()` compares the unit with the monitor's saved ID; it cannot distinguish that ID from the one this lease actually created.

I injected a CPU-only fault with a syntactically valid frozen launch receipt returning invocation **A**, while `systemctl show` reported a same-name active invocation **B**, six matching selected-GPU workers and low host available memory. With `check_plan`, resource probes and stop call mocked, `run()` wrote `monitor_worker_binding.json` for **B** and called `stop_exact(B, "host_pressure_or_swap")`; it did not reject the A/B mismatch. The probe output was:

```text
returned_A_current_B_stop_attempt [('bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', 'host_pressure_or_swap')]
bound_receipt_invocation bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
```

No real unit was stopped. The ordinary test `test_monitor_refuses_foreign_invocation_stop` checks only `stop_exact(A)` against a current B; it does not exercise the monitor's initial binding. A same-name turnover before monitor startup therefore defeats its intended exact-owned stop rule. Also, the terminal branch at lines 127–140 does not compare the ending unit's invocation to the bound one before accepting summary files. These are ownership and evidence issues, independent of the replay's numerical correctness.

## Required versioned repair

Before live admission, bind the monitor to the exact invocation returned in this lease's durable systemd launch receipt and the parent-owned lease identity, with a create-only/hash-linked proof. On initial A/B mismatch, fail closed without stopping B. On terminal, require the saved invocation's terminal proof rather than summary-file presence alone; reject turnover and unresolved launch identity. Add CPU faults for returned A/current B at startup, turnover at terminal, and an ambiguous launch return. Retain the frozen capture, 0.02/0.10 gate, rank-32 no-update replay, resource caps, and exact cleanup. Independently review the versioned repair and perform fresh parent resource/lease admission before any GPU job.
