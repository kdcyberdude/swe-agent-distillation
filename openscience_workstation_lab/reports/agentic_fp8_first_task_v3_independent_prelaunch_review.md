# AGENTICFP8TASK3 independent prelaunch review

**Decision: approved for one bounded mini-SWE integration task after fresh parent resource admission.** `APPROVED_AGENTICFP8TASK3`

The frozen wrapper SHA256 `7644d1a9649324d51c51fb466aaaedfd6559bc0e15d0cd018b160f5b8eb0c5bb` and proposal SHA256 `852220fc172961406145bc6f26ae72801f4a921b10d8cb5bbd2c6ce44287c262` match current bytes. The candidate manifest is the same proposal bytes. The v2-to-v3 change replaces only the task runner interpreter with the documented `benchmarks/agent-env/bin/python`, adds pinned interpreter/environment files and an import/version/path preflight, and advances the one-shot experiment ID/paths. The existing Agentic-27B online `fp8_per_channel` PP3 server, physical RTX4090 GPUs2/3/4, port8036, canonical #9 `fastapi_14492`, mini-SWE runner/verifier, generation limits, Docker cleanup and resource request are unchanged.

The preflight runs the task interpreter with `-I` and confirms imports of `litellm` and `minisweagent`, versions `1.102.1` and `2.4.6`, exact module paths, interpreter symlink target, and pinned bytes for the interpreter, `pyvenv.cfg`, LiteLLM module and distribution metadata, and mini-SWE metadata. It executes in `validate()` before the server `Popen` or Docker access. The negative test injects a missing LiteLLM import and confirms early rejection without `Popen`. The prior transitive monitor/source pins and negative drift test remain. CPU `run_one.py --help` also passes using this interpreter, unlike TASK2's missing import.

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_first_task_v3 -q
Ran 7 tests in 17.480s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_first_task_v3.py --dry-run
exit 0; candidate_pending_independent_review; runner uses benchmarks/agent-env/bin/python

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/agent-env/bin/python benchmarks/run_one.py --help >/dev/null
exit 0
```

This fixes the specific TASK2 setup failure only. Parent must independently reconcile GPUs, Docker slot, port, unit and source bytes before launch, then inspect terminal cleanup. A single shortened task cannot establish a 24-task FP8 solve rate, disk size reduction or OpenScience-harness quality. No GPU, Docker, model server, task or verifier was launched by this review.
