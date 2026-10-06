# Agentic FP8 automatic bash candidate and first task route

Frozen CPU candidate on 2026-09-29. **Pending independent prelaunch review and parent resource admission. No GPU, Docker, shell tool, task, or verifier was run by this candidate.** It is a protocol diagnostic, not a quantization accuracy result.

## Contract and observed precursor

`AGENTICFP8BASH1` returned one closed `bash({"command":"pwd"})` tool call with `finish_reason=stop`, 39 raw generated token IDs, and a parsed matching call. That predecessor forced named `bash`; its parent summary says no shell command was actually executed. Mini-SWE's `LitellmModel._query()` supplies `tools=[BASH_TOOL]` and no `tool_choice`, so the next isolated uncertainty is automatic choice. The proposed request retains the identical `BASH_TOOL` literal (AST equality checked) and `pwd` prompt but sets `tool_choice="auto"`; temperature 0, top-p 1, seed 20260929, 512 output tokens, and `return_token_ids=true`. A pass requires one closed raw `bash(pwd)` call, parsed matching arguments, `finish_reason=stop`, and matching generated ID count/usage. No actual shell command runs in this probe. A model that chooses a final answer instead of a tool fails this particular diagnostic; that does not by itself establish benchmark quality.

The exact local `models/agentic-27b` revision is `2173ae2effcf4237ac75bb802ad150fba2e447f2`. The server plan uses installed vLLM online `fp8_per_channel`, pipeline parallelism 3 on physical RTX4090 GPUs 2/3/4, port 8035, max model length 262144, one sequence, qwen3 XML tool parser, and qwen3 reasoning parser. It references the original local checkpoint read-only; it creates no compressed disk checkpoint or disk-size reduction. The lease request is 8 CPU threads, 64+32 GiB host RAM estimate/reserve, 21+2 GiB per GPU estimate/reserve, no Docker slot, 100 GiB minimum disk free, 2 GiB output allowance, and a 900-second systemd runtime plus 20-second stop bound. A 930-second GPU reservation includes reconciliation margin. The wrapper monitors cgroup swap and GPU headroom, has a 300-second readiness limit, an 840-second internal deadline, a 120-second HTTP limit, and saves exact request/response bytes, IDs, finish reason, telemetry, and cleanup receipt. Parent must verify live cleanup and reconcile the lease; a receipt alone is insufficient.

## First actual task route after protocol pass

The predeclared first FP8 integration task is canonical **#9 `fastapi_14492`**, chosen before new FP8 results by minimum saved historical elapsed time in the frozen first-24 cohort (235.576 seconds). Its saved BF16 mini-SWE episode was verifier-resolved, but this selection is for a bounded integration smoke, not an accuracy estimate. Use the repository's `benchmarks/run_one.py` mini-SWE runner, its existing `data/tasks.jsonl` task, snapshot/reset, Docker environment, telemetry proxy, and strict verifier. Keep the original BF16 result untouched. The runner's local server alias must be `agentic-27b-fp8-channel` while `--model` remains `agentic-27b` to preserve checkpoint provenance. Give the smoke its own output directory and parent-controlled resource lease, task deadline, Docker slot, GPU service lifetime, and cleanup proof. The first bounded task may use a finite step/output/tool budget as an integration qualification; such a run must be labeled separately from the first-24 comparison, which needs matched BF16 generation and episode limits.

Proposed runner arguments inside an admitted parent-managed service, with the FP8 server already ready and a separately admitted one-container slot:

```text
GRPO_LAB_BOUNDED_DOCKER=1 benchmarks/.venv/bin/python benchmarks/run_one.py \
  --model agentic-27b --harness mini-swe-agent --instance fastapi_14492 \
  --base-url http://127.0.0.1:8035/v1 --served-model-alias agentic-27b-fp8-channel \
  --context 262144 --max-output-tokens 4096 --max-steps 8 \
  --tool-timeout-seconds 120 --temperature 0 --top-p 1 --seed 20260929 \
  --output-dir openscience_workstation_lab/experiments/AGENTICFP8TASK1
```

Before promotion, parent should confirm the exact runner's server alias handling, capture server config bytes and checkpoint revision, check Docker reset/cleanup and verifier image, and verify raw API tool calls from the task. A one-task smoke cannot estimate first-24 solve rate. A qualified comparison must then run all frozen 24 under a predeclared common sampler and matched limits, with BF16 and FP8 model-server route differences explicitly recorded.

## CPU evidence and hashes

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_auto_bash_probe_v1 -v` passed 6/6. `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_auto_bash_probe_v1.py --dry-run` passed. The manifest is intentionally `candidate_pending_independent_review`; its `--execute` path rejects launch until a separate review artifact and parent admission. The wrapper's review marker is a consistency check, not independent authorization.

- `adapters/agentic_fp8_auto_bash_probe_v1.py`: `7157aaac5e7eab869c1b0930a9ea7871102f921555041a141654c9d8a0c38e5b`
- `tests/test_agentic_fp8_auto_bash_probe_v1.py`: `14df9793e67d00bdbec7dc5b844484e7a2bcbcabb607d6e515611c7126fd0754`
- `configs/agentic_fp8_auto_bash_v1_proposal.json`: `709d88b1f4f05e06a5218f50069be1e70d0b9274c8f61fe2efde9e30797dc2f8`
- `cohorts_v1.json`: `799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9`
