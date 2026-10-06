# Agentic FP8 TASK3 runner environment candidate

**Status:** Frozen CPU candidate pending independent review. No TASK3 GPU, Docker, model server, or task episode has launched.

The [TASK2 terminal summary](../experiments/AGENTICFP8TASK2/parent_terminal_summary.json) shows the exact local Agentic-27B server reached readiness with online `fp8_per_channel` on RTX4090 GPUs 2/3/4. Its mini-SWE runner used `benchmarks/.venv/bin/python`, then failed `ModuleNotFoundError: No module named 'litellm'` before a model call, Docker actor, or verifier. This is an infrastructure failure, not a solve-rate observation.

The [TASK3 adapter](../adapters/agentic_fp8_first_task_v3.py) changes the existing `benchmarks/run_one.py` subprocess interpreter to the documented `benchmarks/agent-env/bin/python`. A CPU preflight runs that interpreter with `-I`, imports `litellm` and `minisweagent`, and checks exact import paths and installed distribution versions (`litellm 1.102.1`, `mini-swe-agent 2.4.6`) before starting the server. It also checks the interpreter symlink target and pins hashes for the interpreter binary, `pyvenv.cfg`, LiteLLM module and distribution metadata, and mini-SWE distribution metadata. The preflight records no secrets or model output. The exact model checkpoint, online FP8 per-channel conversion, PP3 4090 allocation, port 8036, task #9 `fastapi_14492`, Docker slot, generation settings, deadlines, and cleanup code remain as in TASK2.

`CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_first_task_v3 -q` passed **7 CPU tests**, including a simulated missing LiteLLM import that rejects before any `Popen` and a check that the runner uses the agent environment. `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_first_task_v3.py --dry-run` passed and resolved the exact new runner argv. `CUDA_VISIBLE_DEVICES='' benchmarks/agent-env/bin/python benchmarks/run_one.py --help` also exited zero. These are admission checks, not a real task result.

Frozen files and SHA-256:

| Artifact | SHA-256 |
| --- | --- |
| [adapter](../adapters/agentic_fp8_first_task_v3.py) | `7644d1a9649324d51c51fb466aaaedfd6559bc0e15d0cd018b160f5b8eb0c5bb` |
| [tests](../tests/test_agentic_fp8_first_task_v3.py) | `02b07e5815fd1bcd1c605f30a98d4a2a95b0175d79e0dd43d133d0fee5584697` |
| [proposal](../configs/agentic_fp8_first_task_v3_proposal.json) | `852220fc172961406145bc6f26ae72801f4a921b10d8cb5bbd2c6ce44287c262` |
| [candidate manifest](../experiments/AGENTICFP8TASK3/candidate_manifest.json) | `852220fc172961406145bc6f26ae72801f4a921b10d8cb5bbd2c6ce44287c262` |

Next gate: independent exact-byte and fail-before-launch review, then parent-only fresh resource reconciliation and one bounded TASK3 lease. No pass rate is attributable to TASK3 until the canonical runner and verifier complete.
