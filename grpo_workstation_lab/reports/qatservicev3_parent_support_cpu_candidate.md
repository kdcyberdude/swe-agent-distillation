# QATSERVICEV3 parent support cleanup candidate

**CPU-only candidate for independent review.** This version changes only the parent support launcher and plan for the frozen QATSERVICEV2 evaluation service. The V2 activation, service manifest, and OpenScience V6 files were not edited. No GPU, Docker, model, or systemd unit was started.

The [independent V2 review](qatservicev2_parent_support_independent_prelaunch_review_v1.md) found that an active promotion attempt without an owned receipt could make `stop()` write a success receipt. V3 now examines every attempted service/support unit. A missing owner receipt blocks cleanup, even if the unit looks terminal. An unresolved marker blocks cleanup. Exact-owned units are stopped only after invocation, PID, cgroup, and command validation; terminal proof requires the saved invocation, zero MainPID, and inactive/failed state. A success receipt is written only when every attempted unit has an owner and terminal proof and there is no unresolved marker. Repeated stops revalidate live terminal state and compare proof records rather than returning from a stale receipt. If ownership was never captured, this helper cannot safely reconstruct it from a command match alone: parent read-only reconciliation and manual exact-owned handling remain necessary.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -m unittest grpo_workstation_lab.tests.test_qatservicev3_parent_support -v
Ran 8 tests — OK
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev3_parent_support.py --dry-run
{"dry_run": true, "service": "grpo-lab-qatservicev2.service", "manifest_sha256_matches": true, "support_units": ["grpo-lab-qatservicev2-telemetry.service", "grpo-lab-qatservicev2-promote.service"]}
```

The tests include the exact active-unowned counterexample from the review, terminal-unowned refusal, an unresolved marker after an owned stop, timeout after exact unit creation, ambiguous foreign process refusal, invocation turnover, launcher-to-vLLM same-PID transition, and repeat stop with a later invocation change. Static dry-run checks the plan/manifest hash only; full pinned-source and resource preflight occurs only under `--execute`.

Exact SHA256: helper `db9c362a6c9f4c54db3c2d38423f22723e636de6d700c662aa824bcfc0d3747e`; plan `ddf33360d9a93d99144404b0ea47fd049540fd9beebf32d7d1bb015b4cb2a07b`; tests `152bf29fd79d971074d02450955ef3278073537bf85b9e9c2a5a626f08bee9fb`. The plan pins its helper plus the frozen V2 service/support sources and the V2 service manifest SHA. It still requires separate parent headroom for the two support units, fresh lease/resource reconciliation, independent approval, and post-stop port/GPU/TMP/lease clearance checks. This remains evaluation-only and supplies no GRPO behavior densities.
