# AGENTICFP8TASK1 independent prelaunch review

**Verdict: FAIL prelaunch source closure.** Do not activate this candidate or start its GPU/Docker lease. The issue is repairable in a versioned candidate; the nine CPU tests and the saved auto-tool protocol replay remain useful evidence.

The frozen wrapper SHA256 `01673e3a1a3763f579662cc1fb50a513d147314c1351974adbc666d14d38acbe` and proposal SHA256 `d1eb643e00341737069aef4bf6346389b34023ecde65e3d47bf1f3e9f285a861` match current files. The wrapper checks local Agentic-27B metadata revision, 12 existing shards, `fp8_per_channel` vLLM serve on physical RTX4090 GPUs 2/3/4, the first-24 cohort and canonical task #9 `fastapi_14492`. Existing `benchmarks/run_one.py` is pinned by hash and receives mini-SWE-agent, isolated output, eight steps, 4,096 output tokens/call, 120-second tool timeout, temperature zero, and seed 20260929. The existing runner prepares a fresh snapshot and invokes its existing verifier. The wrapper checks its own lease, selected GPU reserve and unit swap, then attempts ownership-scoped Docker cleanup. These are CPU/source observations, not a real task result. The run is a mini-SWE integration smoke; it is not yet an OpenScience-harness result or a 24-task accuracy comparison.

**Blocking finding:** `agentic_fp8_first_task_v1.py` imports `agentic_fp8_channel_diagnostic_v1.py` as `previous`, then uses `previous.prior.monitor`, `previous.prior.base.gpu_rows`, `previous.prior.base.GPU_UUIDS`, and an inherited server argument chain. None of `agentic_fp8_channel_diagnostic_v1.py`, `agentic_fp8_channel_protocol_v1.py`, or `agentic_fp8_channel_probe_v1.py` appears in this wrapper's `SOURCE_PINS`; `validate()` does not verify their bytes. The monitor is the only asynchronous enforcement of the 2-GiB GPU reserve, cgroup swap, and vLLM OOM log checks. An unreviewed change to that inherited code can alter a safety gate while the frozen wrapper, manifest, current tests and `validate()` still pass. A CPU monkeypatch replacing `previous.prior.monitor` with a no-op left `validate(manifest)` passing. This is a source closure failure, not an observed machine drift or a claim that the present monitor code is malicious.

Repair: version the wrapper, pin and check these three transitive modules before launch, and include a negative CPU test that changes the checked monitor source digest and proves rejection before `Popen` or Docker access. A direct local monitor implementation would also close the gap, but duplication is unnecessary. Re-freeze the wrapper and proposal, rerun bounded tests, and request a new independent verdict. Preserve the original failed `AGENTICFP8AUTOBASH1` wrapper status; its raw replay only qualifies one automatic `bash(pwd)` wire response, not tool execution in Docker.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_auto_bash_replay_v2 openscience_workstation_lab.tests.test_agentic_fp8_first_task_v1 -q
Ran 9 tests in 3.182s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_first_task_v1.py --dry-run
exit 0; candidate_pending_independent_review

Synthetic mutation test: replaced the imported monitor callable in memory, called validate(manifest), observed PASS, then restored the original callable. No workspace source was edited by the test.
```

No GPU, Docker, model server, verifier, or real task was launched by this review. Parent should retain candidate status and schedule a versioned CPU repair before this task consumes the three 4090s.
