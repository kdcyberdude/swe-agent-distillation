# BF16 telemetry manifest repair: CPU evidence

The first `LEARNERBF16SHAPEV1` attempt produced no phase receipt. Its telemetry service failed before sampling with `KeyError: 'gpu_uuids'` at `orchestration/sample_resource.py:71` (archived `experiments/LEARNERBF16SHAPEV1/telemetry_unit.log`). The exact-unit monitor recorded `telemetry_heartbeat_missing` in `experiments/LEARNERBF16SHAPEV1/monitor_receipts/stop.json` and stopped the owned job. This is an infrastructure stop, not a BF16 numerical result.

The controlled `manifest.json` identifies GPUs by physical indices and specifies `timeout_seconds_max: 1200`. Its bound `launch_manifest.json` supplies the six GPU UUIDs and the effective `timeout_seconds: 1200`. The telemetry sampler previously required UUIDs and `timeout_seconds` directly in the controlled manifest. It now keeps that original path for manifests with both fields. Otherwise it reads the launch manifest only after checking experiment ID, the SHA256 of the controlled manifest, artifact directory, physical indices, any controlled UUID/timeout fields, the timeout cap, and one unique UUID per selected GPU. A mismatch aborts before sampling or writing a heartbeat.

## Verification

- `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_sample_resource_launch_manifest_v1.py` → `9 passed in 0.02s`. Tests cover the legacy path with no launch file, a fallback `main()` heartbeat with mocked sampling, and identity/resource mismatch rejection. No GPU, Docker, or systemd call is made by these tests.
- `/usr/bin/python3 -m py_compile grpo_workstation_lab/orchestration/sample_resource.py grpo_workstation_lab/tests/test_sample_resource_launch_manifest_v1.py` → exit 0.
- A read-only call of `telemetry_request` on the archived BF16 controlled/launch manifests returned `6 1200` (GPU UUID count and timeout). This does not claim a successful live telemetry sample.

## Exact source hashes

| File | SHA256 |
| --- | --- |
| `orchestration/sample_resource.py` | `c69d7f13119f56cfdbd98ddab874e0edb041c99b33df9ee7a233982a267e2a39` |
| `tests/test_sample_resource_launch_manifest_v1.py` | `6e7b7c9814bba843d51d82ed7a30c96f7f99b4ad9ab2edbd6392ef2adcc99e5f` |

The archived external control plan pins the old telemetry source hash `30f199abc957a528659ff3cfd9a90ee83462771c38c7a12742870a320611fd37`. The orchestrator must freeze a new control plan, conduct independent review, reconcile the stopped attempt and resource leases, and authorize any bounded retry. This CPU repair alone supplies no BF16 forward, update, or context-length evidence.
