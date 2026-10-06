# QATSERVICEV4 evaluation service CPU candidate

**Status:** CPU candidate awaiting independent prelaunch review and parent resource admission. No GPU, Docker, systemd unit, model load, model request, or task was launched for this candidate. V3 remains frozen and blocked.

## Scope and repair

This is a new, one-shot, evaluation-only **zero-adapter** service under `experiments/QATSERVICEV4`. It keeps the exact existing local `models/gemma-4-31b-it-qat-w4a16-ct` checkpoint and pinned vLLM 0.30 overlay, PP3 on physical RTX5090 GPUs 0/1/5, localhost port 8023, `--max-model-len 65536`, and rank-32 *serving capacity*. This is not a LoRA update, GRPO rollout, or 65,536-token qualification.

The independent V3 review reproduced a promotion failure when the missing-listener witness failed for a third time while a second socket read saw the listener appear. The V4 promoter retries **only** that exact witness `ValueError` when the follow-up count is zero or one, within the existing 300-second deadline. The next full witness must attest the single listener's **owned PID/cgroup/invocation** or reject it. Two or more listeners, and repeated unrelated errors including a foreign owner, still fail closed after three identical ready-state errors. Promotion and failure receipts remain create-only. V4 retains V3's parent exact-invocation ownership, pidfd stop, private TMP identity, activation/worker receipts, telemetry, and bounded 7,200-second lease settings.

V4 uses entirely new versioned launcher, activation site, TMP helper, attestor, promoter, telemetry, parent helper, plan, manifest, preflight metadata, test and report files. Its preflight metadata copies the **previously recorded** 23-GB local weight hash and file identity; this CPU check did not reread all model weights. The source plan pins 10/10 local dependencies and the V4 manifest. The parent helper's fake inactive-unit preflight passed those pins.

## CPU evidence

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev4_eval_v1 -v`: **9/9 passed**, including the exact `0, 0, 1` listener-readiness transition followed by a successful fourth witness; duplicate listener and foreign owner failures; main versus worker initial environment; Python-prefixed server exec; terminal cleared invocation; PID reuse/turnover; and unresolved support-launch return/timeout. No real process was signaled.
- CUDA-hidden `--dry-run` passed for `grpo_workstation_lab/adapters/qatservicev4_launcher.py`, `grpo_workstation_lab/adapters/qatservicev4_attest.py`, `grpo_workstation_lab/orchestration/qatservicev4_promote.py`, `grpo_workstation_lab/orchestration/qatservicev4_telemetry.py`, and `grpo_workstation_lab/orchestration/qatservicev4_eval_parent_support_v1.py`. Each was invoked with its `--dry-run` flag under `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''`; the first four used `benchmarks/.venv/bin/python`, the parent helper `/usr/bin/python3`.
- Fake dormant-unit `preflight(Dormant())` with `PYTHONPATH=grpo_workstation_lab/orchestration` passed: `{'preflight': 'pass', 'source_pins': 10, 'unit': 'grpo-lab-qatservicev4.service'}`. It performed no systemd launch.

## Frozen source hashes

| File | SHA256 |
| --- | --- |
| `adapters/qatservicev4_tmp.py` | `54a8795a18b76436d093ff460ff4daafc2e14f6405e8baf0a168a48ad9f931b0` |
| `adapters/qatservicev4_activation_site/sitecustomize.py` | `e73f5efa244ea16da86c0e0b8d674f8c6ebadfcc47f7e08a5934c121c5df1452` |
| `adapters/qatservicev4_launcher.py` | `1ac2ea99e3d875a733e2709322c51560394620a94e78ba5d0450627f40961161` |
| `adapters/qatservicev4_attest.py` | `b82625bfb5c0a6dc39d4bd9af9d247180761e00e7c12a520f23c377efa3a9667` |
| `orchestration/qatservicev4_promote.py` | `23795947ad5b37c965271e9029bcbd306f95033c9290940625206c0753835224` |
| `orchestration/qatservicev4_telemetry.py` | `a36fe448b94913f03830dcd1a62714d1e8db522161abb7f161980fee679652f9` |
| `orchestration/qatservicev4_eval_parent_support_v1.py` | `46be70cda90e17c4135fba1ffe4ecfe4f6007bc9db3edb0f099bd190817aa027` |
| `configs/qatservicev4_eval_parent_support_plan_v1.json` | `4e4ebe497fe730e04409011279a5cb3f82932b12c0502e312f2b784af4fb8904` |
| `experiments/QATSERVICEV4/manifest.json` | `03c003a585ca96e33aaff43cec1af18001ba325fd2befc1dacdd00ffbf721d20` |
| `experiments/QATSERVICEV4/model_full_hash_preflight.json` | `cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843` |
| `tests/test_qatservicev4_eval_v1.py` | `c33e345d03cb62c536416f3c4ca429cc64999b34071833da25c17333512a96c3` |

## Live gates and dependency

The independent reviewer must check the new source/manifest pins, listener transition, foreign/duplicate handling, exact-owned launch/stop and test scope before parent admission. Only the parent may reconcile leases and unrelated processes, authorize a bounded live service, and inspect actual promotion, resource telemetry, cleanup and exact terminal proof. The V4 code's proposed parent entrypoints are `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev4_eval_parent_support_v1.py --execute` and `--stop`, but these commands are **unexecuted** and do not establish a working service.

The independently reviewed OpenScience real-task V6 adapter binds QATSERVICEV2. It must **not** be pointed at V4. A separately versioned, reviewed V7 task binding/lease is required after V4 is independently approved and promoted live. No OpenScience task, verifier result, GRPO cycle, or target-context stress case is claimed here.
