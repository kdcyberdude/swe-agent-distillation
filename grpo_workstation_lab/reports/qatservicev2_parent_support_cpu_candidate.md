# QATSERVICEV2 parent support launch candidate

**CPU candidate for independent review; no GPU, model, Docker, or systemd unit was launched.** The parent-only helper `orchestration/qatservicev2_parent_support.py` reads the frozen manifest and `configs/qatservicev2_parent_support_plan.json`, checks exact source/command hashes, and asks the existing `lease_run.py` to acquire the shared resource lease and start the 7,200-second QAT service. It then starts separate bounded telemetry and promotion units. Promotion does not start an OpenScience task; task admission is a later parent action.

Before each unit creation, the helper writes a create-only attempt receipt. A successful launch requires current systemd InvocationID, MainPID, cgroup, and `/proc/<pid>/cmdline` to match the exact approved command. It saves these in create-only owner receipts. A timeout after unit creation stops that unit only if this identity proves ownership. Ambiguous ownership writes `parent_support_unresolved.json`, refuses foreign cleanup, and blocks another launch. The stop command checks the same invocation/PID/cgroup and is idempotent. The service command may move from the frozen Python launcher to its exact `execve` vLLM argv while keeping PID and invocation.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -m unittest grpo_workstation_lab.tests.test_qatservicev2_parent_support -v
Ran 4 tests — OK
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev2_parent_support.py --dry-run
{"dry_run": true, "service": "grpo-lab-qatservicev2.service", "manifest_sha256_matches": true, "support_units": ["grpo-lab-qatservicev2-telemetry.service", "grpo-lab-qatservicev2-promote.service"]}
```

The fault tests cover timeout after exact unit creation, ambiguous foreign process, invocation turnover, and the service `execve` command transition. Dry-run is a static plan/manifest check; only `--execute` performs the full source, lease, and live-system preflight. A live promotion may terminate before parent ownership is captured; in that case this helper conservatively writes an unresolved marker and requires parent reconciliation.

Parent commands after independent acceptance and live resource reconciliation:

```text
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev2_parent_support.py --execute
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev2_parent_support.py --stop
```

These are proposed commands, not executed evidence. This service is evaluation-only and cannot supply GRPO behavior densities. Exact SHA256: helper `d1eec2cd4ad3d9c1608bb9167bbc76d2469387fba582278a9da3da61a9472016`; tests `89ff7ab40ebc020a5ce3937c5e7146d8448618420b8cc634552e1db0cb23456f`; plan `af323e916290950b7cc7fcb76491c09a4078f80bef8707efbe0ffe8b3351c3da`.
