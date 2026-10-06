# AGENTICFP8TASK2 independent prelaunch review

**Decision: approved for one bounded mini-SWE integration task.** `APPROVED_AGENTICFP8TASK2`

The v1 source-closure failure is repaired. Frozen wrapper SHA256 `1384811f80ef0440f1b21b5305b704f2f6556c95ae0b720726ba9ad0d686e2f3` and proposal SHA256 `3cdbf78da70562e94c18620be9e1829dbeaefbac71e11db6074c465a6ec3e4d5` match current bytes. The three inherited modules governing server arguments, selected GPU identity/query, and the asynchronous GPU reserve, swap and OOM monitor have current hashes matching the wrapper's `SOURCE_PINS`: diagnostic `89cecb861e5a21eb191afe005023dd744797c568b65fac5dbeb1bf5e0b14aaab`, protocol `cd9c964ad51cf468b2f5150743fb15d5a99c8b061606081d17d3f3a734b01f93`, probe `108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b`. `execute()` now calls `validate()` before its independent-review gate and before process or Docker access. A negative test injects a mismatched digest for each inherited module and confirms early rejection without `Popen` or `subprocess.run`.

The diff from rejected v1 changes only the experiment ID/paths, those three source pins, and early `execute()` validation. Its task, online vLLM `fp8_per_channel` server, PP3 physical RTX4090 GPUs 2/3/4, port8036, exact local Agentic-27B revision check, saved auto `bash(pwd)` replay, mini-SWE `benchmarks/run_one.py` runner, verifier, bounded eight steps/4,096 output tokens, 1,500-second task deadline, 2,100+90-second unit limits, one Docker slot, selected-GPU reserve and zero-swap checks, and ownership-scoped cleanup are unchanged. Canonical #9 `fastapi_14492` remains the predeclared minimum-duration task in the frozen first24. No hidden verifier input is passed into the actor's context by this wrapper. A parent must still inspect the live Docker and unit state before reconciling the lease, especially after any ambiguous cleanup.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_auto_bash_replay_v2 openscience_workstation_lab.tests.test_agentic_fp8_first_task_v2 -q
Ran 10 tests in 3.751s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_first_task_v2.py --dry-run
exit 0; candidate_pending_independent_review; exact runner/server/resource controls printed
```

This approval permits only the first real-task integration smoke after fresh parent GPU/Docker/port admission and exact-source recheck. A single task with shorter limits is not an OpenScience-harness result, a 24-task FP8 solve-rate comparison, or evidence of a disk-size reduction. No GPU, Docker, server, task or verifier was launched by this review.
