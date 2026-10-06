# APV3OUTLIERTRACE2 CPU package

Status: CPU prepared for independent exact-byte prelaunch review. No GPU, Docker, HTTP, model load or unit launch was performed. TRACE0 and TRACE1 rejected proposal bytes remain intact. This package addresses all four blockers in `reports/apv3_outlier_trace1_prelaunch_review.md`.

## Controlled diagnostic

The frozen TRACE2 manifest preserves the original #5 FIRST capture (1,302 prompt IDs, 183 generated IDs, indices 88/103/147/156; prefix lengths 1391/1406/1450/1459 and full length 1485), saved raw server and learner scores, packed QAT base, six GPU0–5 UUIDs, rank-32 alpha-64 q/v zero adapter, math SDPA, 30 softcap and no optimizer step. Full `None` attention mask evidence remains the explicitly *inferred* causal-row hash derived from observed `is_causal=True`; sliding row hash is from the observed tensor. The selected head stages and raw logprobs remain in each rank receipt. This is a mechanism diagnostic; APV3FIRSTREPLAY0 parity remains failed.

`orchestration/apv3_outlier_trace2_monitor.py` parses at least seven physical GPU rows, requires exactly one well-formed reading for each target index 0–5, ignores index 6 and other unrelated cards, and stops if any selected card has <2048 MiB free. Malformed, missing or duplicate target rows fail closed. Five-second samples can miss brief between-sample dips; rank-local physical-free gates run before load and before/after all five forwards.

The monitor gives `load_policy` a 720-second maximum with one exact-PID stack signal at 600 seconds, accommodating the roughly six-minute CKPT1 load observation without an unbounded exception. Initial and forward progress retains one signal after 30 seconds and a stop after 120 seconds. Exact-unit elapsed time remains capped at 1800 seconds. Progress parsing skips only a concurrently incomplete final JSONL line; it rejects malformed completed lines. First rank failure is fsynced before distributed teardown, preserving the primary exception.

## External launch plan

`experiments/APV3OUTLIERTRACE2/external_controls_plan.json` freezes the complete GPU lease command, resolved GPU `systemd-run` argv, and monitor/telemetry `systemd-run` argv. Each control unit has its own name, 1800-second RuntimeMaxSec, Restart=no, CPUQuota=100%, MemoryMax=1 GiB and separate append stdout/stderr log path. The GPU unit has RuntimeMaxSec=1800, KillMode=control-group, Restart=no, CPUQuota=1600%, MemoryMax=160 GiB, MemorySwapMax=0 and append `unit.log`. The plan pins manifest, monitor, base monitor, telemetry and lease-source hashes, 5-second telemetry, one-shot stack/no-progress limits, six selected indices and excluded GPU6. Monitor startup checks the exact frozen plan and complete GPU launch argv/return code from `launch.json`, then binds to one invocation, cgroup, main PID start ticks, executable and command. Parent must reconcile the live lease and start/verify all three exact units. No launch receipt exists yet.

## CPU verification

- `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_outlier_trace_v3.py` — 8 passed. Covers seven or more GPU rows, missing/duplicate/malformed target rows, physical reserve stop, >120-second load, 600/720-second load bounds, forward 30/120-second rules, incomplete final JSONL, frozen systemd commands, rank exception, mask provenance and source pins.
- `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_outlier_trace2_monitor.py --preflight` — `ready: grpo-lab-apv3outliertrace2.service`.
- `/usr/bin/python3 -m py_compile grpo_workstation_lab/adapters/apv3_outlier_trace_v3.py grpo_workstation_lab/orchestration/apv3_outlier_trace2_monitor.py` — passed.

Independent reviewer should verify exact bytes/source pins and freeze the parent launch receipts against `external_controls_plan.json` before a GPU lease. Completion would provide only a diagnostic trace, not training or parity admission.
