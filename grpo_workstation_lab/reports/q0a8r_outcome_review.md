# Q0A8R independent outcome review

**Verdict:** failed eight-token diagnostic; no SDPA or Flex backend result and no optimizer update. This does not qualify a 1,025-token or 65,536-token training path.

## Contract and provenance

The [Q0A8R manifest](../experiments/Q0A8R/manifest.json) requests six physical GPUs 0–5, exact local QAT source (archived SHA256 `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`), rank-32 alpha-64 q/v LoRA, an eight-token synthetic SDPA-then-Flex forward/backward comparison, and no optimizer. Its command adds only `--no-gradient-checkpointing` to Q0A8's command. The [launch receipt](../experiments/Q0A8R/launch.json) shows `systemd-run` accepted the unit at 18:16:32 UTC with an 1,800-second cap, 160 GiB cgroup memory limit, and zero swap limit. Its recorded source hashes match the archived manifest and five code snapshots (verified by `sha256sum`). The source digest is an archived assertion and was not a fresh hash of the 23 GB model.

## Observed outcome

The [unit log](../experiments/Q0A8R/unit.log) records CUDA allocator failures on all six ranks at 18:23:56–18:23:59 UTC. Attempts included 232,783,872-byte and 962,592,768-byte allocations with less free memory than requested. The parent stopped the unit after this clear failure; torchrun logged signal 15 at 18:24:44 UTC. `systemctl --user show grpo-lab-q0a8r.service` then reported `ActiveState=failed`, `Result=exit-code`, `ExecMainStatus=1`, `MemoryPeak=13706596352` bytes (12.765 GiB), and `MemorySwapPeak=0`. The terminal [heartbeat](../experiments/Q0A8R/heartbeat.json) and telemetry also report `failed`.

The [source snapshot](../experiments/Q0A8R/code_snapshot/grpo_workstation_lab/adapters/qat_attention_probe.py) prints a `qat_attention_pass` only after a full backend forward/backward, gradient audit, and post-pass reserve check. The log has no such receipt, no final `qat_attention_probe` result, and no Python traceback identifying an operation. The exact failing operation is therefore unproven. It occurred before the first completed backend pass; load completion and entry into the first SDPA pass cannot be established from these records. Flex was not reached as a completed pass.

From 97 five-second [telemetry samples](../experiments/Q0A8R/telemetry.jsonl), sampled peak used GPU memory was 31,498 MiB on each physical 5090 GPU 0 and 1, 24,075 MiB on each 4090 GPU 2–4, and 32,041 MiB on 5090 GPU 5 (all first seen at 18:24:01 UTC). These exceed the manifest's 21 GiB estimated per-GPU peak plus 2 GiB reserve. Minimum sampled host `MemAvailable` was 207.305 GiB. Maximum sampled cgroup use was 12.420 GiB; systemd's recorded peak was 12.765 GiB. Every sampled cgroup swap value was zero, host `SwapFree` was constant, and systemd recorded zero swap peak. No host-memory or swap limit caused this failure in the captured evidence.

The single-factor retry **falsifies sufficiency of disabling gradient checkpointing** to avoid Q0A8's OOM under Q0A8R's conditions. It does not establish that checkpointing is harmless, identify the allocation's owner, or isolate the full cause; Q0A8 and Q0A8R both lack a successful backend receipt.

## Smallest next diagnosis

First compare the archived Q0B and Q0A8R operation paths on CPU, focusing on the first extra retained tensor or full-model materialization around load, explicit-mask forward, selected-logprob calculation, and backward. For any parent-approved guarded retry, add flushed phase markers and allocated/reserved/free CUDA readings immediately after load and before/after forward and backward on each rank, with a pre-phase free-memory abort. This would locate the first memory jump without assuming a kernel or checkpointing cause. Keep real optimizer and longer-context admission closed.
