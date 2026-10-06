# QATSERVICEV6 independent CPU prelaunch review

**Decision: PASS for one exact bounded evaluation service attempt, conditional on fresh parent resource admission.** `APPROVED_QATSERVICEV6_EVAL`. No actionable new bug was found. No GPU, systemd unit, Docker container, model request or native task was launched by this review.

## Exact package and witness repair

The [manifest](../experiments/QATSERVICEV6/manifest.json) is `59d9c037c99d6f630d977e87101d7cbd373ff8e1431c3b09f0bfe83b5696e771` and the [parent support plan](../configs/qatservicev6_eval_parent_support_plan_v1.json) is `3201c4e3a13d4b77d53d73c71e11b44cdd9974e810937a1d17afbcdc1f8adf43`. All 12 candidate files, 11 parent pins and 36 launcher pins match; 52 distinct runtime/source pins and 66 complete reviewed source/evidence files are bound in the [machine decision](qatservicev6_eval_independent_prelaunch_review_v1.json) and an independent source archive. Original V5 files and reviewed implementation pins were preserved.

V5 loaded its model and listener but its reused witness retained NATURAL14's module default `PRE_SHA`, producing the actual promotion failure. V6 assigns the pinned QAT preflight receipt digest to the unchanged witness immediately before its real `attest_pre` call. The new tests and independent faults execute that real witness against archived V5 resident/import/scope receipts with injected CPU process/lease snapshots. Serving argv is byte-for-byte equal as a Python list to V5: local Gemma QAT W4A16, PP3, max length 65536, raw logprobs, no async scheduling, rank32 serving capacity and no loaded adapter.

## Independent CPU and checkpoint evidence

All 14 focused tests passed. Launcher, attestor, promoter and telemetry dry runs passed with the actual planned benchmark Python; parent dry run passed with `/usr/bin/python3`. The parent source preflight and attestor's actual source gate also passed independently. Six independent checks cover exact runtime caps, unchanged serving argv, CUDA remaining uninitialized, four current checkpoint identity mutations and 13 real witness identity/environment/resident/config/lease mutations. All 17 mutation subcases reject their altered input. [Raw commands, stdout/stderr, source archive and checks](../experiments/QATSERVICEV6_INDEPENDENT_CPU_REVIEW1/checks_v1.json) are retained.

The pinned V6 full-file receipts are unchanged copies of September 30 evidence. This review independently scanned the whole 23,265,352,448-byte checkpoint on October 1 at `2026-10-01T12:16:11.520976+00:00` in 20.990 seconds: SHA256 `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20` matches. Device 66307, inode 64768465, size and mtime 1780676363000000000 ns remained identical before/after. [The independent full-hash evidence](../experiments/QATSERVICEV6_INDEPENDENT_CPU_REVIEW1/independent_full_weight_hash_v1.json) does not rewrite a pinned receipt; the preflight's sub-microsecond fields represent receipt metadata writing rather than scan duration.

## Resource and live boundary

The exact manifest reserves RTX5090 GPUs0/1/5, port8023, eight CPU threads, 48 GiB RAM estimate plus 32 GiB reserve, 27.5 GiB estimated VRAM plus 2 GiB reserve per GPU, zero Docker slots, 100 GiB disk floor and 7200+90 seconds. Shared lease arguments apply 80 GiB MemoryMax, zero swap, Restart=no and KillMode=control-group. Telemetry/promoter each have one CPU, 2 GiB, zero swap and finite 7200/360-second caps. These estimates do not prove new target-length memory fit. Disjoint 4090 validation can overlap after independent admission and aggregate host capacity checks; six-GPU training needs this service drained.

Fresh parent admission and exact original invocation/PID/start/cgroup ownership remain mandatory. Before a task or request, require actual promotion and the SHA-linked private pre-request attestation; no such live receipt exists at review time. Parent cleanup must prove the original process/cgroup and selected GPU/port/lease/TMP release. A later terminal-looking reboot unit proves current absence only and does not establish controlled stop or experiment success.

The separate V9/V6 task binding is outside this service decision. This CPU PASS does not establish a task/verifier outcome, full resident equivalence, source58 policy parity, K6, optimizer update, serving sync, distributed resume, compaction or an actual 32768-input plus 32768-output call.
