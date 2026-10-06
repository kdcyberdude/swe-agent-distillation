# AGENTICFP8TASK2 CPU repair candidate

Status: **candidate pending independent prelaunch review**. No GPU, Docker, model server, task, or verifier was run for this repair.

This version preserves the failed v1 proposal and changes the source-closure gate only. The wrapper pins and validates the three transitive local modules behind its inherited server arguments, selected GPU query, and asynchronous GPU/swap/OOM monitor. `execute()` now validates the complete manifest and source pins before the independent-review gate or any process/Docker access. A negative CPU test simulates changed source bytes for each transitive module and confirms execution raises `Source drift` before either `subprocess.Popen` or `subprocess.run`.

The unchanged proposed task is canonical #9 `fastapi_14492` from the frozen first-24 cohort. It uses the existing local Agentic-27B checkpoint, online `fp8_per_channel` serving, PP3 on physical RTX4090 GPUs 2/3/4, port 8036, existing mini-SWE runner/reset/verifier, one Docker slot, eight steps, 4096 output tokens/call, 120 seconds/tool, temperature 0, seed 20260929, and the v1 resource limits. The new one-shot artifact ID, unit, and output path are `AGENTICFP8TASK2`, `grpo-lab-agenticfp8task2.service`, and `experiments/AGENTICFP8TASK2/`. The shorter smoke limits still do not qualify an accuracy comparison.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_auto_bash_replay_v2 openscience_workstation_lab.tests.test_agentic_fp8_first_task_v2 -q
Ran 10 tests in 3.840s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_first_task_v2.py --dry-run
exit 0; admission candidate_pending_independent_review; exact task/server/resource controls printed
```

Frozen SHA256 values:

- `adapters/agentic_fp8_first_task_v2.py`: `1384811f80ef0440f1b21b5305b704f2f6556c95ae0b720726ba9ad0d686e2f3`
- `tests/test_agentic_fp8_first_task_v2.py`: `038a08639929b343e9656abac4a7665f40aa0096c463dd740683aa2eb2a224a7`
- `configs/agentic_fp8_first_task_v2_proposal.json`: `3cdbf78da70562e94c18620be9e1829dbeaefbac71e11db6074c465a6ec3e4d5`
- pinned inherited diagnostic: `89cecb861e5a21eb191afe005023dd744797c568b65fac5dbeb1bf5e0b14aaab`
- pinned inherited protocol with monitor: `cd9c964ad51cf468b2f5150743fb15d5a99c8b061606081d17d3f3a734b01f93`
- pinned inherited probe with GPU query: `108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b`

Independent reviewer should check exact bytes, source closure, and safety/cleanup behavior. Parent alone may activate admission after an approved independent review and fresh shared resource reconciliation. A real task result remains unobserved.
