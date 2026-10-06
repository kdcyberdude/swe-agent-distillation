# QATSERVICEV7 independent terminal failure review

**Decision: failed startup; no approval marker.** One V7 attempt was consumed. The immutable prelaunch review remains preserved as historical evidence; this report records its actual outcome and the missed runtime guard.

| Severity | Location | Finding |
| --- | --- | --- |
| P1 | [resident_identity_v3.py:158](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/vllm30_v2_resident_identity_v3.py:158) | Actual V7 launches with `max_model_len=32768`, while its post-load checker requires `65_536`. All three PP workers raised the same configuration exception at line 161, preventing engine startup and promotion. |

## Original outcome and evidence

Main PID **231428**, start ticks **2363615**, invocation **e7b1adc4439d4fff8e197f0812044e91**, on host boot **09094cbd-bca7-42e7-8cdd-982e16a2f337**. Engine PID 231902; worker PIDs 232135/232136/232137. The original journal records exit **1/FAILURE**, and the failed unit retains that original invocation. Weights-loaded logging is present; HTTP startup did not complete. No successful resident receipt, HTTP request, token capture, promotion, or result is recorded.

The actual `resident_hook_v5.after_model_load:81` calls the frozen checker. CPU fixtures independently reproduce the exact ValueError at 32768 on all three ranks. Changing only the context to 65536 passes this initial check and reaches the deliberate next-class cutoff, without tensors, model values, or CUDA. `capture_after_request:264` also calls the same checker, so a separate candidate must bind relevant callers consistently.

The complete 67-file source map was verified against live files and the candidate archive. The launch archive contains three direct sources and those pins also match; it is not represented as a complete runtime archive. Package SHA `d1cefe8f6ad51b8afc535ed054befe84b218e779dad9e98513ec66e6ce64fba1`; actual manifest SHA `e135f70152528f248879f0fe5a83c5885f31419b68202ccbadf42ecd601b267d`; parent plan SHA `0ba63b3dcdabdb7506a9d13d5d6d976651eeabb17ee66bb31e2d1f1e4a7d4ecf`. Parent admission SHA `239b9e779de8adc2dc1d35c924187d790dc99b1dfeefe979f046b49be96278ec`.

## Missed prelaunch coverage and nested search

My prelaunch review missed this deterministic runtime guard. Its archived V5 witness fixtures changed server argv but bypassed actual resident capture. Original approval JSON SHA `966b2e921da4bd5c12c1e6808acd41332505685f6918c89ae08040f17b8cdc7f` and MD SHA `31c0944e599ae1d8d2734e21be37d3d1d7684d20f7cdba362c9334143c565dd9` are unchanged.

The frozen NATURAL14 witness itself has **no separate 64k model-config predicate**; its resident metadata checks omit max context. A complete 67-source search also finds legacy NATURAL14 launcher defaults at lines 123 and 182. That legacy launcher is not V7's actual launcher. Tokenizer vocabulary numbers are irrelevant. The reachable 64k runtime guard is `resident_identity_v3.capture_base_resident` at line 158, reached at startup and through the nested post-request helper.

## Terminal ownership and cleanup

All original main, engine, worker and support processes are gone, and original cgroups are absent. Exact parent support-stop receipt SHA `882dc30ec5238516853ae2b3b1c7e6713afb7e0106df749435d5631f02b3d407` binds the original service/support owners and returned receipts. The V7 lease ended at **13:37:17.859953 UTC**. At the independent snapshot **13:45:36.781951 UTC**, GPUs 0/1/5 were clear, loopback port 8023 had no listener, and V7 TMP was absent. The main journal reports 110.308719 CPU seconds, 23,748,198,400 bytes memory peak and zero swap. Collected support-unit default success fields do not establish their original exit outcome; exact owner chains, same-boot journals, parent stop proofs, and absent processes/cgroups establish terminal cleanup.

## Scope

This is a CPU and read-only terminal audit. No GPU work, HTTP, model loading, source edits, unit/lease changes, or retry occurred. No serving readiness, model/policy parity, training, or memory-fit claim follows from the failed attempt. A separate 32k candidate needs the actual matching checker binding, CPU coverage of that runtime configuration path, independent review, and fresh parent admission.

Machine-readable report: [JSON](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/qatservicev7_eval_independent_terminal_failure_review_v1.json) — SHA `2ac5180b43326f66a9a83bc52059ea0fb636a007938998599af2a5f392e51a12`. Detailed command results, reproduction, journals, guard receipts, source map and artifact hashes are bound in that report. Reviewer command failures for this terminal audit: **none**.
