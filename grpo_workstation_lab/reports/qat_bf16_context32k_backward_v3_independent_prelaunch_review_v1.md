# Capacity3 independent prelaunch review

Decision: **approved conditionally for one bounded synthetic full-model 32768-token BF16 rank32 forward/backward attempt, with zero optimizer steps.**

Marker: `APPROVED_BF16_CONTEXT32K_BACKWARD_V3`.

## Exact bindings

- Candidate package v2: `315ef6b97be15de7a1c213781ad395e2f3545728d3d10331c7b09d27af61abba`.
- Manifest: `7030c1811870b6042d8fff8612d1e335c96f30f6e7d3a0b0f661cf648a73b188`.
- Root launcher v2: `496385062476223117c7468e564e537739bdfee81c7800745c84157dc703f72a`.
- All 128 live and read-only archived sources match, including all 94 runtime pins and the actual helper/parallel-lease dependencies.
- Current checkpoint device/inode/size/mtime matches the existing full-hash proof `4083c7b7073582371502681f8b7bee1d128cbfe75c4e584c5c763b2129496c29`; no new full hash is claimed.

## Independent checks

The worker is exactly the reviewed Capacity2 worker after the factory/version identities and exception trace limit are normalized. The actual path retains exact 32768 input tokens, 16384 action positions, BF16 loader and rank32/alpha64 adapters, shared head-softcap arithmetic, existing pageable CPU activation storage, real backward, finite nonzero q/vB gradient audit, zero initial A gradients and frozen-base checks.

The grouped attention CPU review is preserved. All six original CUDA primitive start/result receipts bind the original owner, GPU UUIDs, source and terminal cleanup. Recorded output/K/V gradient differences are zero; Q-gradient maxima are at most 0.000244140625, inside the recorded 0.0003 gate. This is a no-model 1024-query/32768-KV tail tile. Raw tensor payloads and profiler counts were not saved; those claims are not inferred.

Thirteen focused CPU cases passed using actual launcher/worker bodies with intercepted runtime operations: successful main/support route and original-owner publication order, duplicate launch rejection, reserve/capacity boundaries, foreign lease/source/reused-unit rejection, main/support effective-cap rejection, and actual worker source/review/owner/shared-lease validation to a first-CUDA sentinel. Owner tick, worker cgroup, review and lease faults reject before CUDA. The exact fixture, raw output and results are embedded in the JSON; no failed fixture attempt occurred and no CUDA initialized.

## Required launch conditions

Root must recheck the exact report hash, package/manifest/launcher and all sources; original Capacity2 and primitive owners must remain terminal and reconciled. All six selected UUIDs must be exclusively clear with exact headroom, required ports free, Docker absent, disk free at least 104 GiB and no active lab lease.

Aggregate reservation is **33 CPU / 201 GiB / zero Docker**: main **32 CPU / 200 GiB / zero swap / 3600+90 seconds**, telemetry **1 CPU / 1 GiB / zero swap / 3690+90 seconds**. Host memory must satisfy total minus 32 GiB ≥ 201 GiB, available ≥ 201 GiB and nonavailable ≤ 32 GiB. Root must bind the original returned invocation/PID/start/command; workers must validate their exact owner, shared lease and effective bounds before CUDA. GPU6 is outside this authorization.

Preserved descriptive factory2/16CPU strings are superseded by the packet's explicit factory3/32CPU corrections and actual executable predicates. No frozen bytes were changed.

## Limits

Full-model backward and memory fit remain unqualified until this actual attempt and terminal audit finish. The primitive memory figures retain reference results and are not paired standalone peaks. Capacity2 OOM and policy numerical failures remain; the repeated-KV attribution is a hypothesis. No optimizer, genuine K6 update/export/resume, policy parity, training, serving or cohort-quality qualification follows. No retry or shorter substitution is authorized. Exhaustive repeats remain deferred.

JSON SHA256: `f2204cea3a50eadba6ac03b03f723e56440954af17746ecd07dd15c7999bf702`.
