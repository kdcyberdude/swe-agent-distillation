# APV3OUTLIERTRACE1 CPU implementation and external controls

Status: CPU prepared, independent review required. No GPU, Docker, HTTP, model load, or live unit was launched by the source author. The rejected APV3OUTLIERTRACE0 proposal and v1 adapter remain intact.

## Frozen diagnostic

`experiments/APV3OUTLIERTRACE1/manifest.json` pins the exact original 1302 prompt IDs plus 183 generated IDs through the archived capture SHA, action indices 88/103/147/156, full length 1485, prefix lengths 1391/1406/1450/1459, six GPU UUIDs, packed QAT base SHA, rank-32 q/v LoRA with zero B, alpha 64, math SDPA, no optimizer step, and archived learner/server raw scores. It pins every adapter/model implementation source SHA and the new monitor, base monitor, and telemetry source SHAs. Result remains diagnostic evidence; original APV3FIRSTREPLAY0 parity failure is not promoted.

The v2 attention prehook records the actual attention module `is_causal` value. An explicit sliding-mask row is hashed from the observed tensor and marked `observed_tensor_row`. A `None` full-mask row is accepted only for a full-attention module with observed `is_causal=True`; the row hash is computed from the implied causal rule and marked `inferred_from_observed_is_causal_not_tensor`. This hash is not a captured tensor. The output retains selected pre/post-softcap logits, full-vocab normalizer, raw logprob, exact IDs, target/query positions, and archived deltas.

On each rank, the first exception after distributed initialization is written with exclusive creation, bounded message/traceback, phase, timestamps, source/input identities, file fsync, and directory fsync before distributed teardown. Teardown failure is reported without replacing the primary exception. Rank progress is appended and fsynced at load and each of five forward boundaries. A SIGUSR1 faulthandler stack file is registered before progress starts. Coordinated zero-swap and physical free >=2 GiB gates run before load and before/after every forward.

## Exact external plan

`experiments/APV3OUTLIERTRACE1/external_controls.json` pins the one `grpo-lab-apv3outliertrace1.service` unit, exact command, manifest and monitor hashes, 5-second monitor interval, telemetry source and command, `Restart=no`, `MemorySwapMax=0`, and `RuntimeMaxSec=1800`. The parent must admit the six-card exclusive lease, verify 40 GiB host RAM and 100 GiB disk reserves, start 5-second telemetry and the `/usr/bin/python3` monitor, and save `launch.json` with the exact `systemd-run` argv/returncode before monitoring. The monitor checks exact unit invocation, cgroup, main PID start ticks, executable, command, environment, launch properties, and source pins before acting. It records durable stop intent; only the still-matching invocation/PID may be stopped.

A rank with no progress gets one pidfd-bound SIGUSR1 stack request at 30 seconds and unit stop at 120 seconds. The monitor also stops at 1800 seconds, on any first-exception receipt, zero swap/host memory pressure/OOM, or any physical GPU free reading below 2048 MiB. It samples every 5 seconds; brief dips between samples may be missed, while rank-local physical gates cover forward boundaries. `sample_resource.py` provides the separate 5-second telemetry log. The monitor is deliberately unable to target another unit.

## CPU verification

- `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_outlier_trace_v2.py` — 5 passed. Covers exact frozen plan/source pins, mask provenance and false causal rejection, fsynced first exception and teardown priority, one-shot signal/120-second stop, physical reserve, 1800-second cap, and rank exception stop.
- `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_outlier_trace1_monitor.py --preflight` — `ready: grpo-lab-apv3outliertrace1.service`.
- `/usr/bin/python3 -m py_compile grpo_workstation_lab/adapters/apv3_outlier_trace_v2.py grpo_workstation_lab/orchestration/apv3_outlier_trace1_monitor.py` — passed.

Independent review should verify source hashes, source/manifest/control agreement, launcher `launch.json` production, live resource admission and monitor scheduling. No result or parity claim exists until a parent-authorized run completes with all six rank receipts.
