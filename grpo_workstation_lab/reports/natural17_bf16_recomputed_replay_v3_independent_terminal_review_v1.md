# Independent terminal review: NATURAL17BF16RECOMPUTEDREPLAY3

**Decision: controlled numerical failure; no terminal approval marker.** The original single attempt completed its measurements, exited1 and cleared its owned resources. BF16 actor/learner policy parity failed the unchanged maximum-error gate.

## Exact binding

- Frozen candidate package: `09607d5e15405b205e2f8645870d06faa733e34ec2c470dcbb44875011067f52`.
- Frozen candidate manifest: `29187050521c3dae99056de5226767a0a98180b230dc3139ff3e1b9f8f215ca6`.
- Actual admitted manifest: `3af3890f0c8b1b2dcd9806374a3b1d09a4943faff8c80d99e979c91eefdb96f2`.
- Control: `fa1e537fbaae1b72ee6daec90d0753104c56a4bdd975932a70cc55d450a54338`.
- Parent terminal/cleanup: `7af3e4581e4d9eb109d87e2a96ad6171c4d4e17c87d261d17d67234fe80aed32`.
- JSON report: `265e83526ccbf0153aaaa3512848adc463a46385696058cc53aa405f61b8c69d`; contains the complete79 execution-source and65 learner-source maps, all raw receipt hashes and independent evidence hashes.

All79 live/candidate/runtime pins and65 live/learner archive pins remain exact. The source58 record and original prelaunch approval remain unchanged. Admission changed only approved status/review/admission fields and the external plan's actual manifest hash. The original plan remains preserved.

## Actual numerical result

Strict gates remain mean≤0.02nats and maximum≤0.10nats. Independent CPU calculations use the actual saved actor/learner score lists and match the published statistics exactly.

| GPU ranks | Full183 mean | Full183 maximum | Actor92 maximum | Suffix92 maximum |
|---|---:|---:|---:|---:|
| 0/1/5, RTX5090 | 0.0117378198 | **0.1930041313 fail** | **0.1436090469 fail** | 0.0982575417 pass |
| 2/3/4, RTX4090 | 0.0120611401 | **0.3233776093 fail** | **0.2689657211 fail** | **0.1705672741 fail** |

All six full-action and midpoint actor comparisons fail maximum error. Mean errors pass. First1 and sliding-active2 actor/prefix comparisons pass on every rank. Sampled suffix checks pass on5090 ranks and fail midpoint on4090 ranks. Largest failing action locations and exact values are retained in the independent raw-score audit.

All six ranks loaded real BF16 checkpoint/model values using `qat_bf16_recomputed_policy_v2`, rank32/alpha64, q60/v50/qNorm60/MLP60 and the recorded typed per-layer/root FSDP topology. Exact IDs/positions and all183 actor/learner scores plus1/2/92 prefix scores were verified. All24 calls recorded120 efficient-attention forwards each: **2880 forwards, zero backwards**, no recorded math/flash/cuDNN fallback. Actual source/dispatch receipts qualify this routing; the retained legacy rank-report `math_sdpa` field is not authoritative.

The real monitor's original terminal audit was reexecuted read-only with its create-only parity writer intercepted. It reproduced `failed_numerical_gate` and exactly reproduced the existing `qat_bf16_recomputed_policy_parity_v1` **fail** record with the exact65 source map. Actual receipts were not edited.

## Original identity, bounds and cleanup

Original mainPID283959/start2948821/invocation`b628550fccee4cd39edd6f98ba7c050a`, same boot`09094cbd-bca7-42e7-8cdd-982e16a2f337`. Its create-only exit receipt, retained unit identity and original user-unit manager journal agree on exit1. Work interval501.643576617seconds is within900. The live effective16CPU/160GiB/noSwap main and combined2CPU/2GiB supports were independently observed. Main memory peak17,507,647,488bytes; swap peak0. All recorded per-rank allocator peaks are within the original caps.100 telemetry samples span15:03:27–15:11:52UTC, maximum gap5.155306seconds; original support journals show monitor453,091,328bytes and telemetry27,095,040bytes peaks with zero swap.

Original main, supports, torchrun and six workers are absent; original cgroups are empty/removed; the original lease ended. Reviewer read-only TCP tables show no listener on8023/8036/29680. The immutable parent15:20:17 snapshot binds selectedGPU0–5 compute-app clearance and empty Docker while unrelatedGPU6/PID11038 remained. No reviewer GPU/Docker operation was issued.

The parent's `_SYSTEMD_INVOCATION_ID` journal selector produced three empty files. Reviewer captures contain4/2/2 original `USER_UNIT`/`USER_INVOCATION_ID` manager records on the same boot, including original resource summaries and main exit1. Collected support default success/status0 fields do not establish their original exit status; original owner receipts, manager terminal resource records, completed monitor/telemetry files and process/cgroup absence establish their completion and cleanup.

## Achieved scope and limits

This attempt measured real **1485-token BF16 no-update forward scoring** across all six GPUs and preserved the failed comparison. It does not qualify BF16 policy parity,32k forward/backward, optimizer/training/update/export/sync/resume or genuine same-task K6. The previously approved Kernel6 FP32-work primitive remains a separate narrow qualification. No numerical root cause is established here.

Both independent verification commands passed on their first attempt. A read-only search included a nonexistent helper filename; that search error is preserved separately and did not affect the completed source/cleanup checks. No launch, stop, retry, source edit or lease mutation was performed by the reviewer.
