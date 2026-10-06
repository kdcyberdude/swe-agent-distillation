# QATSERVICEV7 independent prelaunch evaluation-service review

Decision: **APPROVED conditionally for one bounded evaluation-service attempt**, pending V6 terminal handover and fresh parent resource admission.

Marker: `APPROVED_QATSERVICEV7_EVAL`.

## Exact package

- Candidate package SHA256: `d1cefe8f6ad51b8afc535ed054befe84b218e779dad9e98513ec66e6ce64fba1`.
- Candidate manifest SHA256: `e135f70152528f248879f0fe5a83c5885f31419b68202ccbadf42ecd601b267d`.
- Parent support plan SHA256: `0ba63b3dcdabdb7506a9d13d5d6d976651eeabb17ee66bb31e2d1f1e4a7d4ecf`.
- Complete source/live/candidate-archive map: **67 entries**, all exact before and after CPU checks. The JSON report carries the full map.
- Reused independent V6 review SHA256: `69ce46763fde653371b4dc97baab70aeb4fccd64c0d1066f07f8f1d94d71d16d`; all its 66 live pins remain unchanged.

The narrow comparison preserves reviewed V6 launcher, activation, attestor, selected-resident witness, promotion, telemetry, bounded support and original ownership/cleanup logic. Changes are fresh V7 unit/output/environment/TMP/receipt identities, matching regenerated pins/plan/manifest, and maximum model length **65536 → 32768**. The launcher additionally records the combined input/reasoning/output ceiling. The frozen evaluation-contract-v2 preserves original partitions and correctness gates while recording **32768 combined** and `min(requested_output_tokens,32768-actual_prompt_tokens)` output room, including template/tools/reasoning/special tokens. Separate input/output ceilings do not permit their sum to exceed the combined ceiling.

No actionable bug was found in this exact package.

## CPU and source evidence

Fourteen existing focused controls passed in **0.065 seconds**. Six independently adapted V6 checks passed in **0.143 seconds**, including **18 mutation cases**: four model-identity fields and fourteen archived witness identity/worker/GPU/listener/activation/selected-tensor/config/lease faults. The old V6 65536 argv is rejected by the actual V7 attestation path. Exact new argv differs from V6 only at max-model-len; V7 environment/TMP ownership replaces old identities and excludes inherited strict-training capture. Real source gates/private hash receipt checks, actual bounded command builders, returned invocation/PID/start/cgroup turnover, compilation/listener races and cleanup are exercised with CPU mocks and temporary fixtures.

Five exact planned interpreter dry runs passed: launcher/attestor/promoter/telemetry use the benchmarks venv Python; the stdlib-only parent uses `/usr/bin/python3`. No GPU/CUDA initialization, model loading, live HTTP, Docker, unit or lease mutation occurred. No CPU command failed during this review.

The witness fixture copies archived V5 evidence and **injects the 32768 server argv** into temporary config. That is a synthetic binding test and supplies no actual 32k service, request, readiness or numerical claim.

## Reused full-weight evidence

The V7 model preflight and parent full-hash receipts are byte-identical copies of V6's receipts. Current file identity matches V6's independent full-weight review before/after: device **66307**, inode **64768465**, size **23265352448 bytes**, mtime_ns **1780676363000000000**, local QAT path unchanged. V6 independently rehashed the full file in this current boot at **2026-10-01T12:16:11.520976+00:00**, obtaining recorded SHA256 `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`. This review checks receipt bytes and unchanged identity and **does not claim a new V7 full-file hash**. A file-identity or source change invalidates this review's binding and requires adjudication.

## Conditional runtime scope

Eligible for at most **one fresh bounded QATSERVICEV7 service/promotion/cleanup attempt**:

1. Keep the current V6 service until its active 16k+16k request reaches a terminal boundary. Preserve that request outcome, then verify exact original V6 service/support/process/cgroup/GPU/listener/TMP cleanup before replacement.
2. Fresh parent admission must bind this exact package/manifest/plan, exclusive GPUs **0/1/5**, port **8023**, and aggregate available CPU/RAM/disk with any disjoint concurrent jobs. This report does not reserve resources or authorize a GPU/unit/lease launch.
3. Retain PP3, rank32 serving capacity with no adapter loaded, raw logprobs, automatic Gemma tool/reasoning parsers, thinking enabled, local pinned QAT checkpoint/activation and no async scheduling. The server enforces configured max-model-len32768; live boundary behavior remains to be measured.
4. Main service bounds remain **7200+90 seconds**, **8 CPU**, **48+32GiB host reservation / MemoryMax80GiB**, no swap/restart, control-group kill, zero Docker, per-GPU estimate27.5GiB plus reserve2GiB, disk free100GiB/quota4GiB. Support units are **1 CPU / 2GiB / no swap/restart**, telemetry7200 and promotion360 seconds with stop20; promotion waits at most300 seconds.
5. Actual returned invocation/PID/start/cgroup, worker activation/import/selected-resident evidence, exact listener and pre-request source/lease/resource attestation must promote the new service before any request. Fresh parent request admission and actual combined-token counts remain required. Promotion starts no task or Docker job.
6. Preserve/adjudicate any launch, promotion, request or cleanup failure; do not silently retry this version. Cleanup signals only the inspected original PID via pidfd after exact start identity checks and requires original process gone/empty cgroup, even when systemd clears the invocation ID.

This source/control approval supplies no actual V7 readiness, full resident-weight equivalence, 32k generation/boundary fit, held-out task quality, policy parity, backward, GRPO/K6, optimizer/update or training qualification. Full resident-weight equivalence remains explicitly false in the selected-resident witness.

Evidence: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/QATSERVICEV7_INDEPENDENT_CPU_REVIEW1`. Reviewed UTC: 2026-10-01T13:18:58.343546+00:00.
