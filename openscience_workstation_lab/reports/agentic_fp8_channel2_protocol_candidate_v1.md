# AGENTICFP8CHANNEL2 protocol candidate, CPU-only

**State:** pending independent review and parent admission. No GPU lease, server, model request, Docker task, or verifier run was launched by this implementation.

## Why this probe

The independently audited [CHANNEL1 terminal result](agentic_fp8_channel1_independent_terminal_review_v1.md) loaded online FP8 per-channel Agentic-27B on PP3 RTX 4090 GPUs 2/3/4, peaked at sampled 18,437/18,745/20,793 MiB used, and kept at least 3,290 MiB free on the tightest card. Its only response consumed 16 reasoning tokens and ended at `finish_reason=length` with no final content or tool call. That result supports another bounded protocol probe, not task quality or long-context success.

The frozen first-24 Agentic baseline's largest recorded `usage.peak_prompt_tokens` is **74,890** for `httpx_3672`; this wrapper verifies all 24 frozen result hashes against `cohorts_v1.json` before proceeding. It generates a deterministic repeated text prompt with **75,617 raw tokenizer tokens**, then requires the live server's `/v1/chat/completions` usage to report at least **75,000 prompt tokens**. Raw content tokenization is a CPU preparation check; server usage is the observed gate.

## Exact bounded work

The new [manifest](../experiments/AGENTICFP8CHANNEL2/manifest.json) requests only GPU 2/3/4 UUIDs, port 8032, PP3, the unchanged local Agentic-27B revision `2173ae2effcf4237ac75bb802ad150fba2e447f2`, installed vLLM 0.30 online `fp8_per_channel`, full 262,144 model length, one sequence, 0.85 GPU utilization, original `qwen3_xml` tool and `qwen3` reasoning parsers, thinking template, and offline environment. The shared GRPO `lease_run.py` enforces exclusive UUID/port admission, 21 GiB estimated peak plus 2 GiB reserve per 4090, 8 CPU threads, 64+32 GiB host RAM budget, no Docker, zero swap, `RuntimeMaxSec=900`, and `TimeoutStopSec=20`. Accounting reserves 930 seconds per card (2,790 RTX 4090 GPU-seconds total), including a 10-second reconciliation margin. The estimate is a lease bound, not a measured long-prompt peak.

After readiness (≤300 seconds), the [wrapper](../adapters/agentic_fp8_channel_protocol_v1.py) sends exactly three progressive requests on one server lease:

1. Deterministic final-answer request with `max_tokens=256`; require nonempty assistant content and `finish_reason=stop`.
2. Deterministic forced `noop` tool request with `max_tokens=256`; require exactly one parsed `noop({})` call with a nonempty call ID, `type=function`, and `finish_reason=stop` for installed vLLM 0.30 named tool choice.
3. The deterministic >75k raw-token prompt with `max_tokens=16`; require reported `prompt_tokens≥75000` and at least one completion token.

The nominal internal deadline is 840 seconds, leaving a 20-second cleanup budget and 40-second margin under the 900-second unit ceiling; the separate systemd stop cap is 20 seconds. Each HTTP request also has an absolute SIGALRM deadline so a trickling response cannot renew the socket timeout indefinitely. Individual HTTP timeouts are ≤120 seconds for the two short checks and ≤600 seconds for the long check, further limited by remaining time. The monitor samples selected GPU memory and worker PIDs, host available RAM/swap, and exact unit cgroup swap every two seconds; it terminates the server on <2 GiB GPU free, any unit swap, or an OOM log line. Each request records its body hash, response ID, usage, finish reason, message/tool fields, UTC start/end, and elapsed time. The long request does not ask for token IDs, so its roughly 75k prompt IDs are not archived. The prompt content hash, character count, raw-token count, and generation rule preserve reproducibility without storing the full repeated body. The wrapper snapshots its own source, imported helper, and manifest, writes a terminal receipt, terminates only its own server process group, and refuses reuse of the candidate ID.

The manifest remains `candidate_pending_independent_review`; `--execute` rejects it before starting vLLM. After a separate review, the parent must supply an approval artifact hash and explicitly approve this **new** manifest before any shared lease launch. A successful result would qualify only answer/tool formatting and an observed roughly 75k-token input with short decode. It would not prove the 262,144-token ceiling, tool execution, SRE resolution, or quantized model quality.

Cleanup attempts TERM, then KILL, and joins the monitor even if the first receipt write fails. A second write records any receipt or cleanup error when storage permits; a hard process kill or persistent disk failure can still leave only the systemd journal and shared lease as terminal evidence. The 20-second stop cap is a systemd bound, while the 840-second internal timer is a nominal wrapper stop target with 40 seconds of runtime margin.

## CPU verification

`benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_channel_protocol_v1 -v` passed eight tests. They cover exact source/manifest pins, 75,617 raw-token generation, lease command/unit/GPU/port, review-gate refusal, named-tool ID/type/finish-reason checks, final/long response rules, hard HTTP timeout, injected receipt-write failure with server cleanup, and 2 GiB monitor stop. `--dry-run` passed and performed no GPU action.

SHA256 at review:

| File | SHA256 |
| --- | --- |
| `adapters/agentic_fp8_channel_protocol_v1.py` | `cd9c964ad51cf468b2f5150743fb15d5a99c8b061606081d17d3f3a734b01f93` |
| `experiments/AGENTICFP8CHANNEL2/manifest.json` | `f4756e788fb1113637e268d48194642a59e19d61789001e05be60f58bae2c2ff` |
| `tests/test_agentic_fp8_channel_protocol_v1.py` | `edda3354c8a95d4e5d6daa92a6c6bbfe261f45ca1f665270a82fa4b5eeba1792` |

Additional pinned SHA256: local tokenizer JSON `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`; `httpx_3672` baseline result `ef39c782eef53fb444e6eabe444607e3a47b405fcbe2d513805346a9950e44da`; imported v1 probe helper `108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b`. CHANNEL2 pins the current shared lease runner SHA256 `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` and installed online FP8, base loader, chat protocol, and chat serving files at the exact CHANNEL1 hashes. It validates model revision, architecture, shard metadata, and all 24 frozen baseline result hashes. The full 54.7 billion tensor bytes have not been rehashed; mixed pipeline kernel correctness, 75k runtime capacity, transient GPU peaks, and completion/tool-call behavior remain unverified until the parent-authorized probe.
