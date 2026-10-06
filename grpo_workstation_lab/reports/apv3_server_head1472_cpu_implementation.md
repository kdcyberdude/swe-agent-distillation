# APV3SERVERHEAD1472 delegated-head diagnostic, CPU implementation

The launched 1471 attempt passed warmup and atomic arming, then reached its one exact 1,450-ID request. Worker PP2 failed before head capture with `actual Gemma4 head unavailable`; no head or result receipt exists. The 1471 hook assumed `logits_fn.__self__` directly owned `lm_head` and `logits_processor`. Installed pinned `vllm/model_executor/models/gemma4_mm.py:2153-2157` shows the outer `Gemma4ForConditionalGeneration.compute_logits` delegates to `self.language_model.compute_logits`; installed pinned `gemma4.py:1638-1642` shows the nested `Gemma4ForCausalLM` owns the logits processor and head. The live failure is consistent with this source-backed nesting. It does not prove that a subsequent head hook will run or that prefill parity will pass.

1472 is a fresh ID, artifact root and set of GPU/monitor/telemetry units. It preserves 1471's atomic post-`LLM()` arming, one-request limit, frozen original IDs, one-capture rule and worker-provenance monitor. The armed hook now resolves `logits_fn.__self__.language_model`, checks that nested model has `lm_head` and `logits_processor`, and temporarily wraps **that processor instance's** `_get_logits` while each prompt-logprob chunk calls the original `logits_fn`. It restores the exact prior method in `finally`. Exactly one pre-softcap selected row is required for query 1448; zero or multiple calls fail closed. The returned logits row comes from the **outer** `logits_fn(states)` after nested processing and any outer suppression (`gemma4_mm.py:2158-2171`). The receipt records whether suppression was configured and whether the target ID was in that set; full-vocabulary FP32 LSE and selected score are computed from this final row. This works with the installed LoRA path because `LogitsProcessorWithLoRA._get_logits` is the instance method called by its delegated `forward` (`vllm/lora/layers/logits_processor.py:153-215`). It avoids a process-wide class mutation. A callable without `__self__`, missing `language_model`, or missing nested head fails closed; the live 1471 callable was an outer bound method according to the source-backed terminal audit.

## Frozen files

| Artifact | SHA256 |
| --- | --- |
| `adapters/apv3_server_head1472.py` | `a321a81dbed6669b8b043d35602220e6ac9061faafaba37fad438217560464e7` |
| `adapters/apv3_server_head1472_instrument.py` | `55177c380673a1ff100d71a417b13b4ee40e53d7c7a856ca90ae110b9a998b74` |
| `adapters/apv3_server_head1472_site/sitecustomize.py` | `3a1a4b3ece05975d0b5c0a77f7b4c2f605aac69dc57bcc34d3c54e505eca6e42` |
| `orchestration/apv3_server_head1472_monitor.py` | `c2cbfb111b1439f0acc70b022a3e3227fc9445aa3d9cddbe44d6b31b8fd1c4db` |
| `tests/test_apv3_server_head1472.py` | `78d2f6f6f291e60402d8f3267111b305880f8195cf83574d937ef46fa600c6d5` |
| `experiments/APV3SERVERHEAD1472/manifest.json` | `08db42e086e769399255cd019d69375f0e5b07772a9e05fdf25eaefa66a866f9` |
| `experiments/APV3SERVERHEAD1472/external_controls_plan.json` | `7cbe2cebba53c2bf4d07ae9b09c8d4e30620d75d2cb57527edcb4ef99d1c165b` |
| installed `vllm/model_executor/models/gemma4_mm.py` | `ee77a4f9884524e35219e8230a65f73eef675f2a23540cb267a25bf7029ea9b7` |
| installed `vllm/lora/layers/logits_processor.py` | `dc7ae097ad47628061a53aec2c8b2d603dd8b38fe20c955b7d48e9248de029d1` |

The manifest pins 18 sources, including both installed Gemma4 model files, base and LoRA logits processors, prompt-logprob worker, actor, hook, site and monitor. The control plan pins the manifest and exact unique lease, GPU, monitor and telemetry argv. Its unchanged resource request is GPU0/1/5 on three 5090s, 1,800-second cap, zero swap, ≥2-GiB selected-card physical free reserve and five-second telemetry, with no Docker, port, tool call or optimizer.

## CPU verification and limits

`/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_server_head1472.py` — **15 passed**. Mock fixtures exercise the outer `language_model.compute_logits` delegation for base and LoRA processor instances without direct outer head attributes; they verify the actual selected pre/postcap row, full-vocabulary score including a mocked outer suppression change, method restoration, warmup passthrough, atomic arming and duplicate/foreign arming rejection. Zero or multiple `_get_logits` calls and a callable with no `__self__` fail closed. `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_server_head1472_monitor.py --preflight` — `ready: grpo-lab-apv3serverhead1472.service`. System Python compilation passed. The new artifact root contains only manifest and plan.

**Runtime uncertainty:** CPU fixtures cannot prove that the real vLLM worker's nested processor method is invoked exactly once for the target row, or that torch compilation preserves this Python hook during the real request. An exact one-request GPU result and independent terminal audit are needed to establish that; a missing/multiple hook call is a failed diagnostic, not permission to retry silently. Parent has placed a simpler unhooked scalar prefill check ahead of any 1472 GPU consideration. If that check and independent 1472 prelaunch review justify it, permit at most **one** separately admitted 1,800-second 1472 attempt under the frozen resource controls. A successful prefill readout does not resolve the original 183-action parity gate or qualify training.

No GPU, Docker, HTTP, systemd unit or model load was run in this CPU implementation. Frozen 1470 and 1471 files and outcomes were not edited.
