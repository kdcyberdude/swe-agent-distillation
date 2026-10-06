# QATSERVICEV5 evaluation service CPU candidate

**Status:** CPU candidate awaiting independent prelaunch review and fresh parent resource admission. This V5 work did not start a GPU service, Docker container, systemd unit, model request or task. QATSERVICEV4 remains an interrupted one-shot record after the host reboot, not a resumable service.

## Evidence driving V5

The [V4 host-reset audit](qatservicev4_host_reset_independent_audit_v1.md) found a promoted pre-request PP3 service and no observed task or model request before abrupt host interruption. Its 30 valid telemetry rows measured a **43.783 GiB peak service cgroup RAM** against V4's 32 GiB estimate, zero sampled swap, and selected GPU peaks 22,290/22,308/22,524 MiB. V5 requests **48 GiB estimated host RAM plus 32 GiB reserve** (80 GiB cgroup MemoryMax from the shared lease helper), 27.5 GiB estimated VRAM plus 2 GiB reserve per selected card, 8 CPU threads, zero swap, no Docker slot, port 8023, 7,200-second service runtime and 90-second stop allowance. The 48 GiB value is a revised estimate with 4.217 GiB over the measured V4 peak; it is not a measured V5 requirement. The parent must check actual current headroom before launch.

The reboot changed the local checkpoint file's `st_dev` from 66308 to **66307**, while inode 64768465, size 23,265,352,448 bytes, `mtime_ns` 1780676363000000000 and absolute path were unchanged. Because metadata alone was insufficient, the parent independently ran the read-only command `sha256sum models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors` from `/home/kd/Desktop/proj/gemma_swe`, exit 0, in **10.695316164 seconds** at 2026-09-30 11:06:58 UTC. The full digest `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20` matches the prior checkpoint. The private [parent receipt](../experiments/QATSERVICEV5/parent_full_hash_recheck.json) records the command, digest and current file identity. The V5 launcher pins that receipt's SHA256 and checks its digest and identity along with the V5 preflight; this CPU implementer did not reread the full weights. The preflight's `started_time_ns`/`ended_time_ns` are metadata-creation timestamps and do not time the parent's full-file scan.

## Versioned service contract

The V5 files are new one-shot paths. The service retains the exact local Gemma 4 31B QAT W4A16 checkpoint, pinned vLLM 0.30 overlay and quantized Marlin serving path, PP3 on RTX5090 physical GPUs 0/1/5, `127.0.0.1:8023`, `--max-model-len 65536`, `--max-lora-rank 32`, raw logprobs and zero loaded adapter. Those values are **configured**, not a measured 32,768-input plus 32,768-output generation. Rank 32 is serving capacity here, not a training update.

V5 keeps V4's independently reviewed 300-second promotion loop: the exact missing-listener error may retry if a subsequent count is zero or one; the next full witness must attest the owned listener. Two listeners or three repeated unrelated ready-state errors fail closed. Its parent helper binds the returned launch invocation, PID, start ticks and cgroup; an exact pidfd stop refuses same-name turnover and requires terminal/cgroup proof. V5 source and lease files are private and pinned. No V4 artifact was edited.

## CPU verification

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev5_eval_v1 -v`: **12/12 passed**. Cases cover the 0,0,1 listener transition, duplicate/foreign failure, exact parent source pins and fake dormant-unit preflight, changed-file-identity parent hash receipt, RAM headroom, worker/main environment, Python-prefixed vLLM exec, terminal cleared invocation, PID reuse/turnover and unresolved support launches. No process was signaled.
- CUDA-hidden `--dry-run` passed for `adapters/qatservicev5_launcher.py`, `adapters/qatservicev5_attest.py`, `orchestration/qatservicev5_promote.py`, and `orchestration/qatservicev5_telemetry.py` using `benchmarks/.venv/bin/python`; `orchestration/qatservicev5_eval_parent_support_v1.py --dry-run` passed with `/usr/bin/python3`. The launcher/attestor/promoter checks included the freshly pinned full-hash receipt. Fake dormant-unit parent preflight validated **11/11** source/receipt pins without launching a unit.

## Frozen hashes

| File | SHA256 |
| --- | --- |
| `adapters/qatservicev5_tmp.py` | `54a88a24e45e2bf1d7edc021544ca8cd0cc40f3e3b1635a6c6927897d9df708b` |
| `adapters/qatservicev5_activation_site/sitecustomize.py` | `19ef665a14a680b2adf53e342b6ed5afa79a2ef43cb1676acdc0585f10dfaddd` |
| `adapters/qatservicev5_launcher.py` | `f96a1e851404d568f3baf682e297b03a8470839eb6f57aa8ac1c88ef4c32bd58` |
| `adapters/qatservicev5_attest.py` | `66bbf0e57208c7265fbfe4e88b749933d00cc14380ab82ef250157f555e54234` |
| `orchestration/qatservicev5_promote.py` | `3bf2bb854f6f87314205d72883684104a7e6fb9d6af33fe923d4112f8877b2a2` |
| `orchestration/qatservicev5_telemetry.py` | `c05a8ec120b8cd0c13b27bb40205fe962d3b6582b299adc3a8ba46b0ac6c66d7` |
| `orchestration/qatservicev5_eval_parent_support_v1.py` | `36ce31310c141d58bf75a5639fb37c81603b13f13bed8ea179e047b321cab158` |
| `configs/qatservicev5_eval_parent_support_plan_v1.json` | `f01c243e7006168fcd3423128378fd237c8fd3d1647e9f3cac80fbcd0ed26e01` |
| `experiments/QATSERVICEV5/manifest.json` | `99fd79292db5bf6d2f4b774965fe9765c400d7e91f7e31550cdb144572decea3` |
| `experiments/QATSERVICEV5/model_full_hash_preflight.json` | `2a3e795434b216f38cca81338d919b850ef934d5fa9b1bafd6ff9b36747b2045` |
| `experiments/QATSERVICEV5/parent_full_hash_recheck.json` | `ef745b9b0cca140618f1985cbb46c840ceb8ebbd9221df49073f51049ca82cef` |
| `tests/test_qatservicev5_eval_v1.py` | `f819d7eff798f8bedd325dcb52cf7cd5b65b1e3ce931777846920c83c639df4c` |

The separately versioned OpenScience V7 task lease must bind the **V5 manifest hash** `99fd79292db5bf6d2f4b774965fe9765c400d7e91f7e31550cdb144572decea3` and precisely these three service source pins, as required by its `service_binding` gate:

```json
{
  "service_id": "QATSERVICEV5",
  "service_manifest_sha256": "99fd79292db5bf6d2f4b774965fe9765c400d7e91f7e31550cdb144572decea3",
  "source_sha256": {
    "grpo_workstation_lab/orchestration/qatservicev5_promote.py": "3bf2bb854f6f87314205d72883684104a7e6fb9d6af33fe923d4112f8877b2a2",
    "grpo_workstation_lab/adapters/qatservicev5_attest.py": "66bbf0e57208c7265fbfe4e88b749933d00cc14380ab82ef250157f555e54234",
    "grpo_workstation_lab/adapters/qatservicev5_launcher.py": "f96a1e851404d568f3baf682e297b03a8470839eb6f57aa8ac1c88ef4c32bd58"
  }
}
```

V7's old QATSERVICEV4 task manifest is diagnostic and nonlaunchable. A new task manifest/experiment ID, independent review of this V5 service and that binding, and a live promotion linked to its pre-request attestation are prerequisites for a real task. The parent alone may perform fresh lease/GPU/port/RAM/Docker admission and launch the bounded V5 service. Its proposed commands are `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev5_eval_parent_support_v1.py --execute` and `--stop`; neither was executed by this CPU implementer. A live task/verifier outcome, controlled stop, GRPO update, compaction and target-context call remain unverified.
