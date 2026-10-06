# VLLM30V2NATURAL2 independent live outcome

**Outcome: resident witness failed on all three PP ranks before promotion or any actor request.** The model/quantization class repair reached the selected-tensor loop, then the witness raised `ValueError: selected base tensor is trainable` on the first selected `input_layernorm.weight` at layers 0, 20 and 40. This records a true `requires_grad` flag in the serving model; it does not demonstrate an optimizer update, actual training of the serving base, or a learner frozen-base violation. The later selected-byte and quantization-structure checks were not reached. No token, SRE episode, reward, GRPO update, compaction, or long-context qualification exists from this attempt.

## Identity and event order

The frozen manifest SHA-256 was `166219cd53af9fd07df739aa1d7cef28f746d388c8567aa9e23c3f8fb208600f`, launch receipt has the exact PP3/rank-32-capacity/65,536-configured-length argv, and the lease receipt records systemd invocation `0f8a3123814f4c5e8de40306a90895f5`, API PID 519504, and physical GPUs 0/1/5. The V3 activation receipts record the staged worker imports at PIDs 520132/520133/520134, paired with monitor `unit.json`/`latest.json` showing owned selected-GPU worker processes. The unit log reports vLLM 0.30.0, the local QAT checkpoint path, PP size 3, TP size 1, `quantization=compressed-tensors`, and Marlin WNA16 selection on the three workers. Those log strings alone are not the full resident-weight witness.

All three private, create-only `resident/guard-failure-pp*.json` receipts have the same invocation and observed classes:

| PP rank / PID | Reached check | Failing field |
|---|---|---|
| 0 / 520132 | outer `Gemma4ForConditionalGeneration`, inner `Gemma4ForCausalLM`, text `Gemma4Model`, `CompressedTensorsConfig` | `model.language_model.layers.0.input_layernorm.weight.requires_grad` |
| 1 / 520133 | same classes | `model.language_model.layers.20.input_layernorm.weight.requires_grad` |
| 2 / 520134 | same classes | `model.language_model.layers.40.input_layernorm.weight.requires_grad` |

The guard raised at `adapters/vllm30_v2_resident_identity_v2.py:189`; matching traceback lines appear in `unit.log`. `monitor_receipts/stop.json` records `resident_guard_failure` for the exact invocation with status `stopped`. No `resident-*.json`, `pre_request_attestation.json`, `resident_promotion.json`, `actor_admission.json`, `actor_start.json`, `/tokenize` request, action request, capture file, native terminal, or join receipt exists. The actor unit stayed inactive and `actor.log` stayed empty. Group/trajectory metrics are therefore inapplicable.

## Resource and cleanup evidence

The service started at 2026-09-29 04:10:52.982 UTC. Systemd monotonic timestamps give approximately **46.1 seconds of active service** before failure; the persistent lease was reconciled at 04:12:11.338 UTC, approximately **78.4 seconds reserved**, or **235.1 reserved RTX 5090 GPU-seconds** across three selected cards. This is setup/failure cost, not generation throughput. The nine 5-second telemetry samples span 04:11:02–04:11:43 UTC. Highest sampled process GPU memory was 13,844/13,844/14,059 MiB on GPUs 0/1/5; highest sampled cgroup `MemoryCurrent` was 22,305,177,600 bytes. Systemd `MemoryPeak` was 23,765,319,680 bytes and `MemorySwapPeak` zero. Sampled cgroup swap was zero, minimum sampled host MemAvailable was 211,536,888 KiB, and no sampled memory-pressure `full avg10` exceeded zero. No OOM evidence appears in these records; sampling cannot rule out a brief unsampled peak.

At independent read-only reconciliation, the service was `failed` with `ExecMainStatus=1`, monitor and telemetry were inactive with success, actor was inactive, `orchestration/state.json` had `active_lab_jobs: []` and the NATURAL2 lease `ended_utc`, the selected GPUs had no compute process and 32,094/32,094/31,896 MiB free, port 8023 had no listener, and the unrelated GPU6 processes remained. `short_tmp_cleanup.json` records exit 0 for the exact private TMP cleanup, and `/tmp/grpo-v2n2-u1000` was absent.

## Evidence and limits

Read-only commands: `systemctl --user show ...`, `ss -ltnpH '( sport = :8023 )'`, `nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader`, `nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits`, `cat resident/guard-failure-*.json`, `cat monitor_receipts/stop.json`, and a Python aggregation of `telemetry.jsonl`. All cited artifacts are under `experiments/VLLM30V2NATURAL2/`; independent prelaunch source/control hashes are in `reports/vllm30_v2_natural2_prelaunch_independent_review.md`.

**Next diagnostic, subject to separate CPU review and a new experiment ID:** determine whether vLLM's inference model keeps default parameter `requires_grad=True` while executing without autograd or an optimizer. A serving flag alone is the wrong proof of the learner's frozen base. Any versioned witness change must continue to fail closed on wrong checkpoint/source, selected resident bytes, compressed-tensors/Marlin structure, PP identity, and adapter state; it should record the flags and explicitly limit what they prove. Do not rerun NATURAL2 unchanged.
