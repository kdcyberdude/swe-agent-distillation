# APV3ONEGEN1470 CPU prelaunch package

**Status:** CPU prepared for independent review; no GPU/Docker/systemd launch or model weight read. This is a separate, unhooked generated-token diagnostic. It does not amend APV3PREFILL1470 or any shared queue/state.

## Installed vLLM source finding

The pinned vLLM 0.30 `SamplingParams.logprob_token_ids` API accepts a specific token ID and returns its logprob alongside the sampled token. The installed sampler's `compute_topk_scores` takes the **raw logits** when `logprobs_mode='raw_logprobs'`; its per-request token-ID branch substitutes the requested target ID for the top-k slot, and `compute_token_logprobs` computes its FP32 log-softmax score. The engine output processor maps that slot into the generated token's `logprobs[0][3927]` dictionary. These source paths and hashes are in the manifest. No forced token, `allowed_token_ids`, `logit_bias`, replay trace, diagnostic hook, or installed-source edit is used. CPU inspection establishes the supported path, not the actual GPU numeric result.

## Fixed one-request diagnostic

Use task **#5 (`fastapi_14301`)**, exact archived 1,302 prompt IDs plus the first **147** generated IDs: 1,449 input IDs, SHA256 `f8f5ece7d7c44bcebac3e9190af21099a1d20050204901521ca93fca4953b379`. The archived next ID is **3927** at position **1449**. The actor validates the frozen capture and full QAT model SHA at runtime before loading. It issues one offline PP3/TP1 vLLM request with `SamplingParams(max_tokens=1, logprobs=1, logprob_token_ids=[3927], temperature=1, top_p=1, top_k=0, min_p=0)`. The sampled one-token ID is recorded then discarded; the score is taken from `outputs[0].outputs[0].logprobs[0][3927].logprob`, even if another token was sampled. Wrong echoed IDs, missing target row, extra/missing generated token, or nonfinite score fail closed.

Engine settings mirror the archived zero-adapter service: original QAT checkpoint, PP3/TP1 on RTX5090 GPUs 0/1/5, model length 65536, utilization 0.75, max sequences 1, max batched tokens 2048, prefix caching, language-model-only, `raw_logprobs`, `enable_lora=True`, `max_lora_rank=32`; **no LoRA request is sent**. The only changed model input is the natural 1,449-token prefix so position 1449 becomes generated output rather than a prompt-logprob position.

The predeclared ±0.01-nat diagnostic windows center on archived natural decode **−1.715817928314209** and 5090 learner prefix **−1.517305612564087**. Outcomes: `near_archived_server_natural_decode`, `near_learner_prefix`, or `neither_reference_unresolved`. A match is one scalar, not 183-action parity acceptance, real GRPO, optimizer qualification, or proof of service equivalence.

## Controls and review boundary

The [manifest](../experiments/APV3ONEGEN1470/manifest.json) and [external controls plan](../experiments/APV3ONEGEN1470/external_controls_plan.json) pin unique artifact root/unit, exact command, source bytes, lease and telemetry argv. The parent must reconcile an exclusive three-5090 lease and preserve `launch.json` plus separate `lease_invocation.json`. Hard cap **900 s × 3 = 2,700 reserved RTX5090 GPU-s**; each selected card requests 27.5 GiB estimated peak plus 2 GiB reserve. Five-second telemetry and the exact-unit monitor stop on <2,048 MiB physical GPU free, swap, cgroup OOM/pressure, host memory pressure, first actor error, 600-second load no-progress, 120-second generation no-progress, or the hard cap. The actor requires a durable exact worker UUID/PID/start/cgroup receipt before the sole request; terminal result validation includes that receipt even if the request completes between monitor ticks. No automatic retry.

CPU commands: `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_onegen1470.py` and `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_onegen1470_monitor.py --preflight`. Tests cover exact archived IDs, target score mapping when a different token is sampled, missing/nonfinite/wrong IDs and token count, command/source/control pins, foreign workers, and terminal fast result. These mocks do not instantiate vLLM, prove memory fit, or predict the score. Independent prelaunch review is required before any GPU lease.

## Source provenance repin v2

Independent evaluation identified two additional installed source files on the actual LoRA-enabled Gemma4 score path: `vllm/model_executor/models/gemma4_mm.py` (outer `Gemma4ForConditionalGeneration`) and `vllm/lora/layers/logits_processor.py` (`LogitsProcessorWithLoRA`). Their SHA256 values are now in the manifest and are checked by the actor before GPU loading. The external controls plan pins the revised manifest SHA. This revision changes no actor/monitor code, model input, request, launch command, or resource limit; the package has never run on GPU.
