# APV3SERVERHEAD1471 CPU implementation and review request

`APV3SERVERHEAD1470` loaded the PP3 workers but failed during vLLM kernel warmup, before the intended one-prefill request. Its installed `warmup_kernels → sample_tokens → compute_prompt_logprobs_with_chunking` path called the lab hook with a short dummy prompt; the strict 1,450-row assertion raised. The 1470 unit log and failed receipts remain untouched. The independent 1470 worker-provenance binding passed, but there is no head or API result from that run.

`APV3SERVERHEAD1471` is a new one-request package with a fresh artifact root and unique GPU, monitor and telemetry unit names. The lab-only hook forwards warmup calls unchanged while `arm.json` is absent. The main process creates that receipt exclusively and fsyncs it **after `LLM()` returns and before `engine.generate`**. Worker processes inherit its absolute path and the main PID/start ticks, systemd invocation ID and manifest digest. Once the receipt exists, the hook checks those fields, the frozen 1,450-ID prompt digest and receipt owner/type; it then applies the original strict shape, ID, raw-mode, head-row and duplicate-capture checks. The main result also verifies that the arming receipt was unchanged and records its SHA256. A stale 1470 receipt cannot arm this version because the path and experiment ID differ.

## Frozen CPU package

| Artifact | SHA256 |
| --- | --- |
| `adapters/apv3_server_head1471.py` | `45d1159626368d517143f143cb1f952546a252d2f8ccf5ad35c58eec0863f6fe` |
| `adapters/apv3_server_head1471_instrument.py` | `26deccb4b336b144b6f817396195b9d597aad58f535acd83a32d00542d9183dc` |
| `adapters/apv3_server_head1471_site/sitecustomize.py` | `f8992f0e81f79bedbc24f9d799f2a37f3417747077d267f2c611e23702a1865f` |
| `orchestration/apv3_server_head1471_monitor.py` | `0856cfd20c9d8dc19ee7eb4fae0ca392b1a9d246900c2292f8a9d234f6f71a40` |
| `tests/test_apv3_server_head1471.py` | `bebe57bc9cbd78847779b4f1724176359298c2877ff6c8e3aba46d8542af2100` |
| `experiments/APV3SERVERHEAD1471/manifest.json` | `cdf753a8e8001682b30d81543f7cf66ba8645a90127e644c98161d14f9862475` |
| `experiments/APV3SERVERHEAD1471/external_controls_plan.json` | `e41508a633d6d4f32daad7acefe2681b26e6dbff64c98371c48d77c37c4cce6f` |

The manifest pins actor/hook/site/monitor and installed vLLM source bytes. The control plan pins the manifest, monitor, lease runner, telemetry source and exact lease/GPU/monitor/telemetry argv. It retains the frozen three 5090 GPUs 0/1/5, 1,800-second cap, zero swap, ≥2-GiB physical free reserve, five-second telemetry, one 1,450-ID prefill request and one discarded sampled token. The adapter does no HTTP, Docker, tool action or optimizer step.

## CPU verification

`/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_server_head1471.py` — **10 passed**. Cases include short `prompt_logprobs=1` warmup pass-through before arming, strict selected-row capture after arming, duplicate and foreign arming rejection, original ID/source pins, one-capture rejection, seven-GPU telemetry parsing and fast-result worker-provenance gates. `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_server_head1471_monitor.py --preflight` — `ready: grpo-lab-apv3serverhead1471.service`. Only `manifest.json` and `external_controls_plan.json` exist in the new experiment root.

## Admission and terminal acceptance

Independent source/control review precedes the parent-owned exclusive GPU lease. Parent must reconcile 1470 and any other lab units, check fresh GPU0/1/5 UUID/free-memory and host/disk reserves, and launch the exact versioned lease, monitor and telemetry commands with separate `launch.json` and `lease_invocation.json` receipts. The terminal audit must require a successful GPU unit and reconciled lease; no stop, error, OOM, swap or reserve-breach receipt; matching unit invocation, cgroup, main and three worker identities; one valid exclusive `arm.json` and `head147.json`; and one `result.json` with `request_count=1`, prompt ID hash, arming/capture/manifest hashes, selected API score equal to the hook's raw prompt score, actual pre/post-softcap selected logit, full-vocabulary LSE and independent FP32 score. Warmup pass-through alone is not a result. The measurement is a one-factor prefill diagnostic; it does not admit the failed 183-action parity, a full episode, or training.

No GPU, Docker, HTTP, systemd unit or model load was run in this CPU preparation.
