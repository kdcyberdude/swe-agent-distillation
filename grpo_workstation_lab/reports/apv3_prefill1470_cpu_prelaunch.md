# APV3PREFILL1470 CPU prelaunch package

**Status:** CPU prepared; independent prelaunch review required. No GPU, Docker, HTTP, systemd unit, or model weight read was performed while preparing this package. The only systemd call was the read-only monitor `--preflight` check of user environment. No launch authorization is implied.

## Question and fixed input

One offline vLLM 0.30.0 PP3 request on physical RTX5090 GPUs 0/1/5 asks whether the unmodified API prompt logprob of token **3927** at prompt position **1449** for archived task **#5 (`fastapi_14301`)** aligns with the archived server decode score or the measured 5090 learner prefix score. The request is exactly the archived 1,302 prompt IDs plus first 148 of 183 generated IDs, 1,450 IDs total, SHA256 `8609fe4bb82efeff29b375a0cf3a2699a079310b4908c9f63dfbb8faf64c4fbe`. The API result must echo every input ID and contain the target ID in `prompt_logprobs[1449]`; the one sampled output token required by vLLM is checked then discarded. Missing, nonfinite, wrong-length, or changed data fails closed.

The predeclared ±0.01 nat windows center on archived vLLM **−1.715817928314209** and 5090 learner prefix **−1.517305612564087**. A third value remains unresolved. This is a one-scalar diagnostic, not a pass of the 183-action raw-score parity gate or a qualified optimizer/GRPO run.

The actor loads the original QAT model path from `qat_train.BASE`, checks the archived 23 GB model-safetensors SHA before loading, and uses PP3/TP1, max model length 65536, GPU utilization 0.75, max sequences 1, max batched tokens 2048, prefix caching, language-model-only, raw logprobs, and **LoRA enabled with `max_lora_rank=32`**, matching the archived server while sending no LoRA request. Sampling is `max_tokens=1, prompt_logprobs=1, temperature=1, top_p=1, top_k=0, min_p=0`. It has no `sitecustomize`, diagnostic head hook, arming file, LoRA request, HTTP, or installed-source edit. LoRA engine support is a frozen serving control; no adapter is applied. Installed vLLM sampling/model source bytes, actor, inherited capture checker, lease, telemetry, and exact monitor are pinned in the manifest.

## Admission and controls

The [manifest](../experiments/APV3PREFILL1470/manifest.json) has a fresh artifact root and unit. The [external controls plan](../experiments/APV3PREFILL1470/external_controls_plan.json) pins the manifest, source, exact lease, GPU, monitor and telemetry argv. The parent must reconcile an exclusive GPU0/1/5 lease, save `launch.json` and a separate `lease_invocation.json`, and start the exact monitor and 5-second telemetry units immediately. No second request or automatic retry is permitted.

The request is **900 seconds maximum × 3 RTX5090 = 2,700 reserved GPU-seconds**; it is a cap, not predicted runtime. Each selected GPU requests 27.5 GiB estimated peak plus 2 GiB reserve. The monitor stops the exact bound invocation on <2,048 MiB physical GPU free, nonzero swap, cgroup OOM/pressure, host memory pressure, first actor error, 600-second load no-progress, 120-second request no-progress, or 900-second hard cap. Runtime memory remains uncertain; 1471's observed maxima (24,630/24,648/24,877 MiB used) are a warmup precedent, not proof this unhooked, adapter-free prefill fits or returns.

The monitor binds lease command, unique unit, invocation, main PID and `/proc` start tick/cgroup, and every selected GPU worker UUID/PID/start tick in the owned cgroup. It writes a durable `monitor_receipts/workers.json` during load. The actor waits up to 15 seconds for that receipt after `LLM` returns and verifies the exact invocation/main identity and receipt hash before its sole request. Both active and terminal monitor paths reject a result without matching durable worker provenance, including a fast result between five-second ticks. The result records its worker receipt SHA and identity. A missing worker receipt yields an actor first-error receipt, not an unbound score.

## CPU verification and review limits

Commands run:

```text
/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_prefill1470.py
/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_prefill1470_monitor.py --preflight
```

Result: **4 passed**; monitor printed `ready: grpo-lab-apv3prefill1470.service`. Tests exercise exact input/response mapping, nonfinite/missing/wrong IDs, one sampled token, frozen command/control hashes, foreign/incomplete worker binding, and a terminal fast-result mock. They do not instantiate vLLM or prove a GPU run fits, completes, or matches either score. Independent reviewer should audit exact manifest/plan/source pins, worker receipt timing and terminal gate, GPU memory estimate, and whether 1472 has already resolved the scalar question before parent considers a lease.
