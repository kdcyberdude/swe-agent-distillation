# Independent live evaluation: VLLM30V2NATURAL0

**Outcome: startup infrastructure failure; the one-token diagnostic did not run.** The parent launched the frozen bounded PP3 service on RTX 5090 GPUs 0/1/5. This reviewer read artifacts and unit state only; it did not start, stop, or alter a service, GPU, or Docker environment.

## Frozen decision rule

I apply `configs/vllm30_v2_natural_contract_v1.json` and `experiments/VLLM30V2NATURAL0/live_gates_plan.json` to this attempt. A capture pass requires a fresh exclusive lease; matching live API/three PP resident and zero-adapter receipts; a successful exact 1,302-ID tokenize response; one natural sampled token; an all-rank same-native-ID request; one finite raw selected worker score joined to the native terminal and HTTP response; and bounded resource use with exact cleanup. A load, prefill, or tokenize-only receipt cannot pass. Missing evidence counts as a failed gate, not as a negative model-quality result.

## Observed evidence

- `launch.json` records the exact `systemd-run --user` service with `RuntimeMaxSec=900`, `MemoryMax=68719476736`, `MemorySwapMax=0`, PP3 on the frozen model and port 8023; source SHA bindings include manifest `4bd51fbb3a739980b053514e0233a9919ae40e1f168ad58527a2ca2395dd5a8f` and V3 launcher `23ee6d5a70e8277936f971e9b5391272f807a1eeb8e0f07e08d3c2ab3f3695b8`. The invocation was `e0362cd2d7384680b2f2d2d86f32b031`, main PID 494993. `lease_invocation.json` records successful lease acquisition.
- `unit.log` starts vLLM 0.30.0 against the selected local model and reports configured max model length 65,536. It then raises `zmq.error.ZMQError` while binding an engine IPC socket: `.../experiments/VLLM30V2NATURAL0/tmp/<UUID>` exceeds the 107-character Unix socket path limit. This occurs in `vllm/v1/engine/core_client.py`/`network_utils.py`, before the engine/model load. `unit.log` SHA256: `a31ce6d5d721c7c406a4a845e415643a4fcf2d840e6e2cbb797a764af3bc97f1`.
- `systemctl --user show grpo-lab-vllm30v2natural0.service` after failure returned `ActiveState=failed`, `MainPID=0`, `Result=exit-code`, `ExecMainStatus=1`, and the same invocation. The monitor and telemetry units were `inactive/dead`; port 8023 had no listener. `orchestration/state.json` recorded no active lab jobs and marked this lease ended at 2026-09-29 03:33:36 UTC. A read-only `nvidia-smi --query-compute-apps` showed only unrelated GPU-de4ab831 processes, not selected GPUs 0/1/5.
- The three telemetry samples span 03:32:53–03:33:03 UTC. Selected GPU memory used stayed at 18, 18, and 193 MiB, respectively; active samples show cgroup swap current 0. `orchestration/state.json` records service `MemoryPeak=1712750592` bytes and about 51.6 seconds from lease start to recorded reconciliation, about 155 reserved RTX 5090 GPU-seconds. These are **setup/lease costs**, not generation or training throughput. The telemetry interval does not establish the exact crash instant or unsampled peaks.
- Only activation/import setup receipts appeared. `resident/` and `capture/` were empty; no pre-request attestation, actor admission, tokenize/action HTTP body, natural join, post-request attestation, or actor output exists. The actor log remained empty. No PP weight-load or sampled-token evidence exists.

## Gate result and next step

The service failed the startup/resident and complete-call gates. The exact exception is a local IPC path-length setup defect caused by the frozen long `TMPDIR`, not evidence that Gemma4 QAT serving, raw selected logprobs, or 65,536-token execution works or fails. There is no SRE task outcome, LoRA update, K=6 group, or parity result to rank.

Do not retry this frozen command unchanged. A revised, private, short IPC/TMP path needs a new source/config pin and a CPU path-length preflight before any separately budgeted service attempt. Preserve this failure and charge its setup time. The primary ReSum reproduction remains binary verifier reward 1/0 within K=6; this run did not reach reward or training.
