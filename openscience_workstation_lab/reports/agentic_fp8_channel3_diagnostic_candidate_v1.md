# AGENTICFP8CHANNEL3 bounded diagnostic candidate

**State:** CPU implementation and dry-run complete; independent review and parent admission pending. No GPU lease, server, model request, Docker task, or verifier run was launched by this work.

## Reason and sequence

The [independent CHANNEL2 terminal audit](agentic_fp8_channel2_independent_terminal_review_v1.md) found that the final-answer check passed, the forced named `noop` parsed as one valid call but ended at `finish_reason=length` after exactly 256 completion tokens, and the 75k prompt was never sent. This new single-use candidate sends only two requests, in this order:

1. The same deterministic long prompt, generated from 5,400 copies of the frozen block. Local tokenization yields **75,617 raw content tokens**. Require observed server `usage.prompt_tokens ≥ 75,000`, at least one completion token, and a returned `prompt_token_ids` list with length equal to reported prompt usage. Save the exact request bytes and full raw response, including the actual prompt IDs.
2. Only after the long response and live resource checks pass, request one forced named `noop` with `max_tokens=512`. Save exact request bytes and full raw response, including generated `token_ids`, `stop_reason`, reasoning/content, tool fields, and usage. Require `finish_reason=stop`, one `type=function` call with nonempty ID, name `noop`, arguments `{}`, and generated ID count equal to completion usage. A valid call ending at `length` remains a failed completion gate, with raw evidence retained for diagnosis.

The [manifest](../experiments/AGENTICFP8CHANNEL3/manifest.json) uses the unchanged local `models/agentic-27b` revision `2173ae2effcf4237ac75bb802ad150fba2e447f2`, online `fp8_per_channel`, vLLM 0.30, PP3 on only GPU 2/3/4, full 262,144 configured context, one sequence, 0.85 utilization, `qwen3_xml` tool parser, `qwen3` reasoning parser, thinking template, offline environment, and port 8033. It requests the same exclusive GPU UUID lease, 21 GiB estimated peak plus 2 GiB reserve per card, 8 CPU threads, 64+32 GiB host RAM, no Docker, zero swap, `RuntimeMaxSec=900`, and `TimeoutStopSec=20`. Accounting reserves **930 seconds per card = 2,790 RTX 4090 GPU-seconds**, including reconciliation margin. These are per-job bounds, not a campaign deadline.

The [wrapper](../adapters/agentic_fp8_channel_diagnostic_v1.py) has a nominal 840-second internal deadline, ≤300-second readiness gate, ≤600-second hard HTTP deadline for long prefill, and ≤120-second hard deadline for the tool call, each further limited by remaining internal time. It samples selected GPU use/free and worker PIDs, host memory/swap, and exact owned-unit cgroup swap every two seconds; it stops on <2 GiB free, unit swap, OOM, process exit, or failed long gate. It snapshots the new source, imported CHANNEL2 and v1 helpers, and manifest before launch. It persists terminal receipts and attempts TERM/KILL of only its own server process group even if an initial receipt write fails. The pending review state refuses execution before vLLM starts.

This is a serving diagnostic. Passing would support observed 75k prefill plus one completed tool-formatted response under this exact configuration. It would not prove the 262,144-token ceiling, SRE task resolution, tool execution, model quality, or FP8 parity with BF16. The previous 54.7 billion BF16 tensor bytes remain the unchanged disk source; online FP8 changes serving memory, not checkpoint storage.

## CPU evidence and exact bytes

`benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_channel_diagnostic_v1 -v` passed **seven** tests. They cover frozen source/manifest/lease identity, pending-review refusal, exact raw request/response preservation, actual prompt-ID accounting, strict tool continuation versus CHANNEL2's length outcome, and proof that a failed long gate never sends the tool request. `--dry-run` passed and reported 75,617 raw content tokens. No GPU action occurred.

| File | SHA256 |
| --- | --- |
| `adapters/agentic_fp8_channel_diagnostic_v1.py` | `89cecb861e5a21eb191afe005023dd744797c568b65fac5dbeb1bf5e0b14aaab` |
| `experiments/AGENTICFP8CHANNEL3/manifest.json` | `e079af7404a8deccba94693e0486e2723861e2a70038a39c08fa3b74cd936cb4` |
| `tests/test_agentic_fp8_channel_diagnostic_v1.py` | `f68e43623ef58f6869a3bcab01fdc83c7c40de69188520ec51abc3c094b48ca4` |

Additional source pins: CHANNEL2 wrapper `cd9c964ad51cf468b2f5150743fb15d5a99c8b061606081d17d3f3a734b01f93`; CHANNEL2 independent terminal audit `d44de6dc40cbc7d672f55cbcefacd6bddef9205dfea85338a1e8e916800ad1a6`; shared lease runner `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307`. The imported CHANNEL2 source pins the exact vLLM online FP8/base loader/chat protocol/chat serving files, model metadata and tokenizer, frozen cohort, and baseline result. Full model shard bytes were not rehashed. GPU transient memory and live long-prefill/tool behavior remain unverified.
