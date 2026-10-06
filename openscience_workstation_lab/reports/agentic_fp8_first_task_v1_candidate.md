# AGENTICFP8TASK1 CPU candidate

Status: **candidate pending independent prelaunch review and parent resource admission**. No GPU, Docker, real task, or verifier ran as part of this candidate.

The first integration task is canonical #9 `fastapi_14492`, selected before FP8 outcomes as the minimum historical BF16 elapsed time among the frozen first 24: 235.576 seconds. The saved BF16 episode resolved, but this one-task smoke is an integration check, not a pass-rate estimate. The selected task is verified against `benchmarks/task_ids.json` and the immutable cohort. The original BF16 result stays untouched.

The new CPU replay independently checks the saved `AGENTICFP8AUTOBASH1` request and response bytes against frozen SHA256 values and the local tokenizer. It accepts the installed vLLM auto-tool `finish_reason=tool_calls`, exactly one closed raw `bash(pwd)` call, matching parsed arguments, and 40 raw output IDs matching usage. It rejects the historical whitespace continuation, truncated/missing IDs, argument mismatch, and wrong finish/choice. The original wrapper `status=failed` and failed unit record are preserved. This qualifies only the narrow auto-tool wire protocol.

The task wrapper uses the exact local `models/agentic-27b` checkpoint, online vLLM `fp8_per_channel`, PP3 on physical RTX4090 GPUs 2/3/4, and port 8036. It starts the reviewed server arguments under the parent lease, then invokes existing `benchmarks/run_one.py` with mini-SWE-agent, original snapshot/reset/bootstrap, and existing verifier. The isolated output is `experiments/AGENTICFP8TASK1/episode`. Limits are 8 steps, 4096 generated tokens/call, 120 seconds/tool, temperature 0, top-p 1, fixed seed 20260929, 1500 seconds/task, and 2100 seconds/unit plus 90 seconds stop. The wrapper detects selected GPU reserve breaches and owned cgroup swap. It searches Docker by an exact bind source inside the unique episode directory plus expected image/name, removes only those exact IDs after the task, and records unresolved cleanup as failure. Parent must independently inspect live Docker, GPU processes, port, systemd unit, and lease before reconciliation.

This bounded smoke has shorter step/output/time limits than the historical BF16 control. A complete verifier result here demonstrates integration only. A later accuracy comparison requires matched BF16 and FP8 limits and sampling across all 24 tasks. The online FP8 representation does not create a smaller checkpoint on disk.

CPU checks:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_auto_bash_replay_v2 openscience_workstation_lab.tests.test_agentic_fp8_first_task_v1 -q
Ran 9 tests in 3.187s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_first_task_v1.py --dry-run
Passed; admission remains candidate_pending_independent_review.
```

Frozen SHA256 values:

- `adapters/agentic_fp8_auto_bash_replay_v2.py`: `48b97e8d180f5e9309ffc6ab4326067285b901f17772db20e6e174ce392c2a61`
- `tests/test_agentic_fp8_auto_bash_replay_v2.py`: `2afed2d0c8fd3fab3cfa44b03e27a3be029f7e1ec213dfdd2e64e703af6419a0`
- `adapters/agentic_fp8_first_task_v1.py`: `01673e3a1a3763f579662cc1fb50a513d147314c1351974adbc666d14d38acbe`
- `tests/test_agentic_fp8_first_task_v1.py`: `868f5417fe6cad11379529e03c08885b570f907ed4088b5fd3d25134cfe2326d`
- `configs/agentic_fp8_first_task_v1_proposal.json`: `d1eb643e00341737069aef4bf6346389b34023ecde65e3d47bf1f3e9f285a861`

Parent may activate only the manifest status, admission, reason and independent-review fields after review. Any changed runner, server, resources or source bytes require a new version/review. Parent alone runs `lease_run.py`, inspects admission, and authorizes execution.
