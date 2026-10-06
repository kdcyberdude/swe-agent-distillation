# Agentic FP8 TASK4 matched-budget candidate

**Status:** Frozen CPU candidate pending independent review. No TASK4 GPU, Docker, model, or task job was launched by this implementer.

The [TASK3 independent audit](agentic_fp8_task3_independent_terminal_review.md) confirmed a real canonical #9 `fastapi_14492` mini-SWE episode on the exact local Agentic-27B checkpoint with online `fp8_per_channel`, PP3 RTX4090 GPUs 2/3/4, and the existing verifier. It had eight valid model/tool turns, then `LimitsExceeded` at the imposed eight-step cap, no patch, and verified failure. TASK3 used a 4,096-token call cap, `temperature=0`, `top_p=1`, seed `20260929`, and a 120-second tool timeout. The [historical BF16 result](../../benchmarks/results/agentic-27b/mini-swe-agent/fastapi_14492/result.json) succeeded in 18 calls and 235.576 seconds with a 65,536-token call cap, no recorded step cap, and no recorded sampling overrides. TASK3 is therefore a protocol smoke rather than a matched-budget solve-rate comparison.

The [TASK4 adapter](../adapters/agentic_fp8_first_task_v4.py) keeps TASK3's exact checkpoint, FP8 conversion, three 4090 allocation, mini-SWE runner, reset/verifier, Docker ownership cleanup, source pins, and agent-environment import preflight. It removes the step, tool, temperature, top-p, and seed overrides and sets `--max-output-tokens 65536`. The runner records `max_steps=None`, null sampling override values, and `tool_timeout_seconds=None`; the adapter rejects a completed result whose metadata differs. The [proposal](../configs/agentic_fp8_first_task_v4_proposal.json) binds the historical result SHA-256 `388284fa7f34874f9365355768055ea5421c9dd132e9088af1a978703da180c8` and preserves task #9, server context 262,144, PP3, one Docker slot, and the exact local model revision.

The episode wall limit is **900 seconds**, about 3.8 times the saved BF16 elapsed time and over 12 times the TASK3 73.59-second eight-step episode; server readiness remains separately capped at 300 seconds. The systemd unit cap is 1,500 seconds plus 90 seconds for stop. These are operational safety limits. The historical result does not record an equivalent wall cap or exact server configuration for its port 8006; TASK4 also changes quantization and GPU type. Report any wall cutoff as a censored operational outcome, not a model solve failure, and avoid claiming all serving factors are matched.

`CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_first_task_v4 -q` passed **8 CPU tests**, including a negative check that rejects TASK3's capped metadata. `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_first_task_v4.py --dry-run` passed and resolved the exact runner/server/resource commands. These checks do not establish a TASK4 solve rate.

Frozen SHA-256:

| Artifact | SHA-256 |
| --- | --- |
| [adapter](../adapters/agentic_fp8_first_task_v4.py) | `7eb26b3f8e6b7c0e42fd04a02346147facabf77397768e95317f4e01498f2306` |
| [tests](../tests/test_agentic_fp8_first_task_v4.py) | `946b92b8a9f30e1660162bac6da6e023d81ca640df4309403c11f18c5e304998` |
| [proposal](../configs/agentic_fp8_first_task_v4_proposal.json) and [candidate manifest](../experiments/AGENTICFP8TASK4/candidate_manifest.json) | `f5bdfe07887fe0d9317ce076186450f7cabe451e7c29aa91e8873684f69fdf4a` |

Next gate: independent source and comparison-contract review, then parent-only resource reconciliation and one bounded TASK4 lease. One task is still insufficient for the 24-task FP8/BF16 accuracy comparison.
