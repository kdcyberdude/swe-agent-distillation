# AGENTICFP8CHANNEL1 independent terminal evaluation

**Verdict:** The bounded FP8 per-channel server **loaded on RTX 4090 GPUs 2/3/4 and served one HTTP chat request**, with sampled VRAM reserve intact and clean terminal unit/lease reconciliation. The intended answer was **not completed**: the 16-token cap ended in reasoning with `finish_reason=length` and `content=null`. This is a short load/API/decoder result only; no 262,144-token request, OpenScience task, tool invocation, quality comparison, or GRPO training occurred.

## Identity and controls

The parent admitted one run at 2026-09-29 05:02:15 UTC; `admission.json` SHA256 `8ad26166e2c7f2cfb04268ac987994391fb94202d2a343c8530dfa7692854637` records the exact selected GPU UUIDs, port 8031 free, no selected-GPU compute apps, 24066 MiB free on each card, host available RAM 221.90 GiB, disk free 689.65 GiB, and an inactive prior unit. The approved manifest SHA256 was `bf059cd5ce6c11019fd452ebb97d62e894cd3d11fe37c6725f1e8928ad95f3c9`. Its review reference matches [the independent prelaunch report](agentic_fp8_channel1_independent_prelaunch_review_v1.md) SHA256 `b6744ab96e512dcf4d68ea586093f7c201de9e92ee9ce148f41133bedfb6cd3c`.

`launch.json` SHA256 `ecbf5710f9acd44a9996d6c25bf7e8e3e146e2b2bfd07afb1fe9dbff9b643146` records a successful `systemd-run` for `grpo-lab-agenticfp8channel1.service`, invocation `3b53d1148d4b423ea1318eb9a975c800`, with `RuntimeMaxSec=900`, `KillMode=control-group`, `Restart=no`, `CPUQuota=800%`, `MemoryMax=96 GiB`, and `MemorySwapMax=0`. It used v2 wrapper SHA256 `b1833a63d7279467afee7b541bd89a3180e8654cf8b04fc1ef2201b5cc1757ef`. The shared code snapshot has the same manifest and wrapper bytes. The wrapper's separate `source_snapshot_v2/` receipt SHA256 `b33d6c797203be94509a3ce8caf8aa2018863cae9ac1890679ece0f8f412144b` also binds the imported v1 helper SHA256 `108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b`. The local model revision recorded by the wrapper is `2173ae2effcf4237ac75bb802ad150fba2e447f2`; full shard bytes were not rehashed.

The live engine log identifies `Qwen3_5ForConditionalGeneration`, vLLM 0.30.0, BF16 compute dtype, PP3, `fp8_per_channel` quantization, model/tokenizer at the selected local checkpoint, and configured max sequence length 262144. It reports quantized linear layers per pipeline rank. The installed OrcaSAQ2 plugin prints an EXL3 embedding/head **registration** message, but its inspected hook only injects an EXL3 config when the active quant config is `Exl3Config`; the engine's active quant config here is FP8. The registration line alone does not show EXL3 weights were used. Loaded-tensor parity and model quality were not tested.

## Measured operation

| Measure | Observed result | Evidence/limit |
| --- | --- | --- |
| Per-rank model load | 10.38/10.74/12.74 GiB reported memory; 14.67/14.65/14.72 seconds | `server.log`, PP0/1/2; model-load phase only |
| Server readiness | 136.49 seconds after wrapper start | `probe_result.json`; includes loading, compilation, cache setup, warmup |
| KV capacity | 280,594 token cache, logged maximum concurrency 1.07 at 262,144 tokens | vLLM sizing log; long call untested |
| Sampled peak GPU used, indices 2/3/4 | 18,437 / 18,745 / 20,793 MiB | 64 `telemetry.jsonl` samples over 137.85 seconds; longest sample gap 2.31 seconds |
| Sampled minimum GPU free, indices 2/3/4 | 5,646 / 5,338 / 3,290 MiB | All above the 2,048 MiB stop threshold; transient unsampled peaks remain unknown |
| HTTP request | `/v1/models` 200; `/v1/chat/completions` 200; 291 prompt + 16 completion tokens | Response carries token IDs and exactly 16 reasoning tokens; no final content or tool call |
| Wrapper completion | `completed_short_probe`, elapsed 138.63 seconds, cleanup `stopped`, server return code 0 | `probe_result.json` SHA256 `cd24535fa139cd971305d19911b87f1d50304698c73b05cad3865212a9620a27` |
| Unit resource accounting | 6m 6.880s CPU time, 60.8G peak host memory, 0B swap peak | `journalctl --user -u grpo-lab-agenticfp8channel1.service`; post-terminal `systemctl show` no longer retains peak fields |
| Reserved workstation time | 201.939 seconds × 3 = 605.817 RTX 4090 GPU-seconds from launch to lease reconciliation | Lease state timestamps; longer than 138.63-second wrapper life |

The request response has `finish_reason="length"`, `message.content=null`, and `completion_tokens_details.reasoning_tokens=16`. The 16 returned token IDs represent reasoning text ending before a final answer. Thus the HTTP/decoder path worked, but this probe did **not** verify a usable answer to “Reply with OK.” The wrapper did not separately timestamp the HTTP call; readiness-to-wrapper-completion is only a 2.14-second upper bound that includes request and cleanup. Decode latency and tokens/second are unavailable as independent measurements. Compile log reports 20.54 seconds for PP0 torch.compile, which should be separated from model-load time in later comparisons.

No selected-GPU foreign PID appears in telemetry: each selected UUID has exactly one stable vLLM worker PID (559537/559538/559539). The server log contains no OOM report; the unit finished with `Result=success` and `ExecMainStatus=0`. A post-stop read found each selected card back at 18 MiB used, only the previously unrelated GPU 6 compute PIDs present, and port 8031 closed. The parent reconciled the shared state at 05:05:43 UTC to `active_lab_jobs=[]`. `journalctl` reports 0B unit swap peak. Together these support a clean bounded load and cleanup; they do not rule out an unsampled transient memory peak.

## Next bounded gate

Treat this as **4090 fit/short decode feasibility**, not completed agent inference. A new versioned experiment should request enough output tokens for the model's reasoning plus final content and require a nonempty final answer or valid tool call; record HTTP start/end timestamps and output-token rate. Keep the same checkpoint, FP8 configuration, PP3, selected GPU/lease policy, and source pins for a controlled follow-up. Then progressively test actual longer prompts and the genuine context ceiling. The logged KV capacity is a sizing estimate, not execution proof. Do not use this 16-token result to compare SRE or OpenScience task quality.

## Read-only audit commands

The reviewer used `sha256sum` on manifest/snapshots/result/logs, `systemctl --user show` and `journalctl --user -u` for unit state/accounting, parsed `telemetry.jsonl` and `probe_result.json` with `python3`, checked `nvidia-smi` process/memory rows, and checked `ss -ltnH` for port 8031. No GPU workload, Docker, service mutation, or implementation edit was performed by this review.
