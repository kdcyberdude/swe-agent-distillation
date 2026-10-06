# NATURAL13 independent prelaunch review

**Verdict: PASS for one bounded natural-token diagnostic, subject to parent reconciliation and fresh admission.** This does not admit a six-attempt group, learner update, or context qualification.

I reviewed frozen proposal SHA256 `d8961042e9b7e6ba4f672c6e79a99d7d77f6b317b60fe7b9c8e2f352de98cc4e`. All 17 proposal file hashes match current bytes, including parent launcher, manifest, controls, gate, actor, monitor, and tests. The full model hash preflight receipt matches its declared `cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843`. Parent `--dry-run` is read-only and passed. No source mutation after freeze was observed at review time; recheck hashes at launch.

NATURAL12 stopped before actor admission because `actor.log` was absent. NATURAL13's parent launcher calls `stage_actor_log()` before the shared lease command. It uses `O_CREAT|O_EXCL|O_NOFOLLOW`, mode `0600`, then checks owner, regular-file type, mode, and zero length. Its fixed actor-admission path verifies the same target. Reuse or symlink fails before GPU admission. The actor still posts to root `/tokenize` and `/v1/chat/completions`; the latter is one natural token using the archived 1,302-ID prompt and neutral sampler. The three RTX5090 UUIDs, port 8023, PP3, exact QAT model, 900-second runtime, 90-second stop, 10-second reconciliation margin, zero swap and zero Docker slots remain in the frozen controls.

CPU commands and results:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural13_parent_launch_v1 -q
Ran 25 tests in 4.501s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural13_parent_launch_v1.py --dry-run
exit 0; cpu_preflight_only
```

The test suite includes create-before-lease ordering, preexisting-file and symlink refusal, actor admission and HTTP route fakes, support launch timeout/identity ambiguity, interrupted actor launch, late unit appearance, and terminal unresolved marker. These tests establish launch safety only. The parent must reconcile NATURAL12, inspect live leases, selected GPU processes, unit, port and temporary directory, then make the sole launch decision. Preserve unresolved support or actor ownership as a resource exclusion; do not reconcile such a case as clear from an inactive service alone. No GPU, Docker, actor, or service was started by this review.
