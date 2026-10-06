# NATURAL16: private terminal receipt and complete first action

**Status:** frozen CPU candidate; independent exact-byte review and parent resource admission required. No GPU, Docker, service, task action, or optimizer run was launched for NATURAL16. [Proposal](../experiments/VLLM30V2NATURAL16/proposal.json) SHA256 `191b8dda90fe8e2756bbbbebafd42f2981976bee3d0e90a3d15e6690c2d4e4d2` pins the package.

## Observed parent failure and immediate repair

NATURAL15 captured and joined one natural token, but it stopped before all-PP post attestation. Its `monitor_receipts/actor_launch_terminal.json` has mode `0664`; `verify_actor_launch` requires `0600`. The inherited `stack_monitor.atomic_json` creates this file under systemd's `UMask=0002`. NATURAL16's versioned monitor calls its local `create_receipt` for this one terminal ownership proof. That writer uses `O_CREAT|O_EXCL|O_NOFOLLOW`, mode `0600`, fsyncs the file and directory, and refuses a duplicate. It does not change the shared writer, NATURAL15 bytes, or unrelated service units. A CPU test sets umask `0002`, observes mode `0600`, and verifies duplicate refusal.

## Conditional complete-action probe

The actor reuses the exact archived task #5 (`fastapi_14301`) first request, 1,302 prompt IDs, neutral sampler, seed `202609281751`, and original `max_tokens=1024`. It makes one live `/tokenize` and one `/v1/chat/completions` call. The vLLM V2 tap, packed-QAT PP3 service, rank-32 serving capacity with no adapter loaded, `raw_logprobs`, disabled async scheduling, and 32,768-input/32,768-output ceilings are unchanged. The 1,024-token cap is only this diagnostic request; it does not qualify the ceiling.

NATURAL16 saves and checks every worker step by contiguous zero-based position, with no duplicate or gap and at most 1,024 steps. It joins raw selected model scores, neutral sampling scores, token IDs, native terminal and HTTP response through the existing strict binder. A successful result additionally requires native `stop`, HTTP `tool_calls`, and exactly one parsed nonempty bash command. `length`, malformed arguments, absent score, incomplete action, or any receipt mismatch fails. The post witness independently reloads every worker receipt and hash and rebinds the final response. The monitor retains the exact actor/PID/cgroup/InvocationID GC checks and now accepts 1–1,024 joined generated tokens. The terminal gate still requires all three PP post receipts and owned cleanup.

The owned lease remains GPUs 0/1/5, port 8023, no Docker slot, 900 seconds active plus 90 seconds stop and 10 seconds reconciliation margin; 3,000 reserved RTX5090 GPU-seconds maximum by this prospective manifest. The one actor has no retry and a 360-second runtime limit. A slow 1,024-token completion can therefore terminate as a bounded failure. Parent must reconcile current resources and obtain independent review before using the proposal's exact parent launch command.

## CPU evidence and limits

- `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural16_action_v1 -q` passed six tests, including production umask, complete/length handling, malformed arguments, two-step ordering, gap/duplicate, and 1,025-step rejection.
- `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural16_resident_launcher_v1.py --dry-run` passed exact checkpoint/source/argv preflight.
- `CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural16_parent_launch_v1.py --dry-run` passed parent control preflight. A CPU import also passed `require_gate_sources()`, `launcher.plan()`, and `parent.preflight()`.

The NATURAL15 post witness is still absent, and this candidate has no live complete-action result. Even a passing NATURAL16 first action is a capture/replay input, not a K=6 task outcome or learner admission. The next serial gates are a separately reviewed no-update learner replay against these exact prompt/action IDs and scores, then an admitted six-reset #5 group with the verifier's binary reward; optimizer entry remains closed until parity, provenance, and objective checks pass.
