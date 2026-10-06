# 32768 combined-token request v1 independent review

**Decision: REJECTED.** One concrete P1 prevents this request from using the current service. No HTTP, GPU, systemd or Docker call was made during review.

| Severity | Location (file:line) | Finding |
| --- | --- | --- |
| P1 | `adapters/resum32k_combined_probe_v1.py:134` | The reused V6 attestor rejects any prior request receipt, and the canceled capacity2 request has already left three request plus three post-request receipts. |

All16 live and archived pins match candidate `6028dc7a91212a8ae48f341d7e88dc895526a850a67187578e3749c85b6d4a45`. Six CPU tests and the actual planned dry run pass. The new budget helper enforces prompt plus generated tokens at most32768; the fixed request uses16384 input plus16384 output. Original11-token prefix,5-token suffix and filler prefix are retained. Parser AST is unchanged from reviewed capacity2; lease-wait AST differs only by the new identity. An initial independent helper assumed a single repeated token whereas the input repeats a multi-token phrase; that helper assertion is preserved and corrected without changing candidate code.

The actual V6 attestor calls the real NATURAL14 witness with require_no_request=True. Read-only inspection found current per-PP request and post-request receipts. An offline replay with those real receipt copies and synthetic process/lease snapshots reproduces `resident count differs or request already admitted` before HTTP. [Trace](../experiments/RESUM32KCOMBINED1_INDEPENDENT_CPU_REVIEW1/reused_service_witness_repro_v1.stdout) and [complete exact-source decision](resum32k_combined_probe_v1_independent_prelaunch_review_v1.json) are preserved.

Retain every prior receipt. Prepare a new versioned attestor with an explicit reusable-service path, retaining source, original invocation/PID/start/cgroup, resident, config and shared-lease checks; bind and review the corrected request separately. The latest user target is32768 total including prompt, reasoning and output. Existing service6 remains configured65536; this caller-budget probe alone cannot qualify an actual32768 server or task quality/training.
