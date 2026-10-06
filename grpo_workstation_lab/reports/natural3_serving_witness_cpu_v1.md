# NATURAL3 serving witness: CPU prelaunch handoff

Status: **CPU-qualified implementation; no NATURAL3 GPU, Docker, or systemd execution yet.** Independent exact-byte review and fresh resource/lease reconciliation are required before the parent may authorize one bounded load. NATURAL0–2 source and outcomes remain immutable.

## Change from NATURAL2

NATURAL2 reached all three loaded PP workers but rejected each first `input_layernorm.weight` because its serving `nn.Parameter` retained `requires_grad=True`. The installed Gemma4/RMSNorm/loader sources and the independent review at `reports/natural2_requires_grad_independent_review.md` support that metadata. NATURAL3 requires and records `True` for the two selected RMSNorm weights and `False` for the selected `weight_shape` plus packed and scale parameters. It still requires exact selected checkpoint byte equality, the same local checkpoint preflight identity, PP layer intervals 0–20/20–40/40–60, `CompressedTensorsConfig` and `compressed-tensors`, WNA16 four-bit/group-32/symmetric, Marlin, zero loaded/requested LoRA, and rank-32 serving capacity. The three selected tensors per PP rank and bounded first/middle/last packed/scale samples are **partial** resident evidence; they do not prove full resident equivalence or learner freeze.

The staged V4 runner changes only the opt-in resident hook imports and adds `after_request_finished(self, finished_req_id)` on `scheduler_output.finished_req_ids` **before** `_remove_request`. It does not treat preemption as completion. On each PP worker, the hook re-reads the same live model's selected tensors and bounded packed/scale samples after the exact native request finishes; it emits one private, create-only post receipt bound to PID, boot ID, invocation, native ID, request receipt hash, resident receipt hash, policy version, timestamp, and unchanged selected hashes. Unknown IDs, duplicate completion, changed bytes/quantization, nonzero adapter, or absent finish receipts fail closed. The actual scheduler behavior on the final one-token PP3 request remains a live hypothesis; a missing PP finish is a recorded failure, not a pass or a retry.

The NATURAL3 actor remains the archived task **#5 (`fastapi_14301`)** first prompt, exact live 1302 prompt tokens, neutral one-token natural generation, zero adapter. The model is the existing `models/gemma-4-31b-it-qat-w4a16-ct`; no weights are copied or downloaded. The launcher configures a 65,536-token total model length with 32,768-input and 32,768-output ceilings. Those are **configuration**, not a 32K+32K execution qualification. The future GRPO contract stays rank 32 and K=6; this diagnostic has zero optimizer updates and no six-attempt group.

## Bounded controller and ownership

The monitor alone creates the private pre-request attestation and all-PP resident promotion by service elapsed 300 seconds. The parent reads and verifies them, then runs the source-pinned fresh actor admission by elapsed 500 seconds and one exact actor command; the actor itself rechecks exact server identity and elapsed ≤500 before its first HTTP request. The actor cap is 360 seconds. The monitor stops the exact owned server on guard failure, missing promotion/admission/start, actor terminal without join, resource violation, or the 895-second wall cap; systemd retains the independent 900-second server cap. Selected GPU free reserve is 2 GiB, cgroup swap limit zero, GPU allocation physical 0/1/5 (PP3), and no Docker slot.

**The monitor, not the parent, runs the exact pinned post witness automatically on first `natural_join.json`.** The witness waits at most 15 seconds for all three native finish receipts. While its child runs, the monitor samples cgroup health, selected GPU free memory/ownership, and resident guard failures about once per second. At 30 seconds from first join it terminates its owned post-witness process group and exact-stops the server. It also exact-stops after a successful source-bound post attestation or a nonzero/missing result. A persisted `post_probe_started.json` without a completed post receipt prevents a restarted monitor from issuing a duplicate post probe. The parent only reads the completed create-only post attestation and reconciles units/leases/temp files; it must not race writing pre, promotion, or post receipts.

The short private `/tmp/grpo-v2n3-u1000` is used for both `TMPDIR` and `VLLM_RPC_BASE_PATH`; the CPU launcher dry-run computes maximum IPC path 85 bytes, below 107. Its cleanup helper refuses a running, deactivating, or nonempty owned service cgroup. No unrelated unit or Docker resource is touched.

## Exact bytes and verification

| Source under `grpo_workstation_lab/` | SHA-256 |
|---|---|
| `adapters/vllm30_v2_resident_identity_v3.py` | `ce8ad151fb169c0391546aec1d16ec743c935138f8323512ec4b0d7dd8c6fcbc` |
| `adapters/vllm30_v2_resident_hook_v4.py` | `c17aecc3e06408cee15e1d27b7ab45a312cb5d2a01e79cb2fa7dffe1f9a5a655` |
| `adapters/vllm30_v2_capture_staged_v4/vllm/v1/worker/gpu/model_runner.py` | `65e3bc2f980bcd0a57de83d416c45ad4a79eb832980c7d09553d3044721d48f1` |
| `adapters/vllm30_v2_activation_v4.py` | `5f40b1dfcd102c0b90db6a8e1e243fd8a4fc7342ca4c510b5aa34e793c6e5140` |
| `adapters/vllm30_v2_activation_site_v4/sitecustomize.py` | `6d4fdf576fb9155a22beac8afa8211012d66c6677d8b5b00de15eaf4ef946150` |
| `adapters/vllm30_v2_resident_patch_v4.py` | `e270f74d8dc45be13ef265e5a9c750fe9af0633d1bc1a7f50c77e8605cc2a3cd` |
| `adapters/vllm30_v2_natural3_resident_launcher_v1.py` | `7bbd08dc35edc1024fc08e6ddd87f5fe6f61fc8b621caad0a075b1efec981c4c` |
| `adapters/vllm30_v2_natural3_live_witness_v1.py` | `3aa076db2575b1a907c4d9f110bbb65c769ce0a2e08f8677cbadcf0754f46ff1` |
| `adapters/vllm30_v2_natural3_actor_admission_v1.py` | `d17c044fcc59031a2e19038880f8061bebd90998fdfd44a042359191c26c5f84` |
| `adapters/vllm30_v2_natural3_actor_v1.py` | `68371210044b6e397de40728ad6ee38a3ef7f672ac47855f8a31a5cd38cd3aea` |
| `orchestration/vllm30_v2_natural3_promotion_v1.py` | `ca0f3c0218b30ec61d39eda3d778579325ad2d694817d3fc7dfec34bfc0930bc` |
| `orchestration/vllm30_v2_natural3_monitor_v1.py` | `f5fa2483b16b1e6e217fc362e0235b5700c2f8bae49fb9b241a02258715a79ed` |
| `experiments/VLLM30V2NATURAL3/actor_control_plan.json` | `953c72a69ea33e606671c9553bc27bc72b4f76671c2222c909def52a00b0f31d` |
| `experiments/VLLM30V2NATURAL3/live_gates_plan.json` | `e67b1123eae9103c539de0b4dd6f06d340f6ade71642d994634223ebd4a29c34` |
| `experiments/VLLM30V2NATURAL3/external_controls_plan.json` | `774fd1d2d036cc04dcbd266ea19418de930bf687d33be0f7d08b241e010c45bf` |
| `experiments/VLLM30V2NATURAL3/manifest.json` | `018c06397c81c43025fc18c3f0e3e61657fa2156f11c8e5529c9f1f915b1dc88` |

The unchanged staged output processor and existing model/tokenizer/source pins are also checked by the launcher and activation overlay. The copied tiny full-file-hash preflight receipt remains SHA `ddc360869adfab1a5fb06189bbf572dcf89a7de63cacb88eaf409e4b04558115`; the 23 GB weight file is **not** rehashed by the retry launcher. Its inode, size, mtime, recorded full SHA, and selected source slices are checked before promotion.

Run CPU verification from `/home/kd/Desktop/proj/gemma_swe`:

```sh
python3 -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_resident_identity_v3.py grpo_workstation_lab/tests/test_vllm30_v2_resident_hook_v4.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_post_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_promotion_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_contract_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural3_cpu_v1.py
/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural3_resident_launcher_v1.py --dry-run
```

Observed before independent review: **52 passed in 1.20 seconds**; source-pinned dry-run passed and reported IPC path 85 bytes. Fixtures cover source-backed true norm flags; packed/scale/shape false-flag drift; selected byte drift; wrong quant/Marlin; zero-adapter request; source-rendered hook placement before request removal; activation/hook boot ID unity; missing, extra, foreign, stale, or mode-invalid all-PP post receipts; automatic post probe; resource-sampled timeout; interrupted monitor with no probe retry; and nonzero post-witness exit.

## Parent launch and stop boundary

The exact executable argv arrays reside in private `experiments/VLLM30V2NATURAL3/external_controls_plan.json`, `live_gates_plan.json`, and `actor_control_plan.json`. After independent source/control review and fresh resource reconciliation, parent may run the `lease_command`, then `telemetry_command` and `monitor_command` from external controls. Once monitor-owned `resident_promotion.json` exists and validates, parent may run only `actor_admission_command` from live gates, then the one actor `argv` from actor plan. Monitor automatically runs `post_command` on join; parent **must not run it a second time**. The parent reads post/terminal receipts and exact-stops/reconciles owned units and private temp after monitor resolution. Any failure consumes this fresh ID; another load requires a new decision and ID.

This is a serving witness diagnostic, not a GRPO learning result. The next required live evidence is three resident receipts, one natural joined token, three native finish receipts with unchanged selected bytes, a successful post attestation, and exact cleanup. Full 32K+32K, compaction, LoRA update/resume, K=6 group, and held-out SRE quality remain separate required gates.
