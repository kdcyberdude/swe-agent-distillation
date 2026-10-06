# QATSERVICEV3 evaluation service CPU candidate

**Status:** versioned CPU candidate for independent prelaunch review. No GPU, Docker, systemd unit, model load, request, or task was launched. All files are new V3 paths; QATSERVICEV2 artifacts and sources remain untouched. This is an **evaluation-only** zero-adapter service and does not supply GRPO behavior probabilities or a training result.

## Why V3 exists

QATSERVICEV2's first promotion stopped after 48.258 seconds/17 tries on three identical missing-listener errors even though the exact service subsequently became ready. A read-only attempted direct recovery then failed before writing output: V2's attestor required the main launch's activation variable and PYTHONPATH in each PP worker's `/proc/<pid>/environ`, while all three workers lacked both. They had already produced exact-PID activation/import and evaluation-scope receipts. The V2 parent stop helper also rejected vLLM's observed Python-prefixed exec argv and required an InvocationID that systemd cleared after terminal exit. The terminal parent summary records no task/verifier result and 993.692 reserved RTX5090 GPU-seconds. V3 is a new one-shot service artifact, not a relabeling of that failed attempt.

## Candidate changes

- The V3 launcher keeps the same local Gemma 4 31B QAT W4A16 checkpoint, vLLM 0.30 pinned overlay, PP3 RTX5090 GPUs 0/1/5, port 8023, `max_model_len=65536`, neutral zero-adapter serving state and rank-32 LoRA **capacity only**. It uses a separate private V3 artifact root and `/tmp/grpo-qats3-u<uid>` marker. The small V3 model preflight file copies the prior full-weight digest and immutable file identity; it does not claim a new 23-GB hash scan. The private activation site records one scope receipt per process while suppressing strict GRPO capture after the installed V2 import overlay activates.
- The V3 attestor still runs the pinned witness's exact PP activation/import/resident receipt checks, invocation, cgroup, selected GPU worker, listener, source and model checks. It separately checks every PID's evaluation-scope receipt and absence of the strict capture variable in its initial `/proc` environment. The exact activation variable and launch PYTHONPATH remain required on the **main** process. This matches the observed PP initial environment while preserving worker runtime activation proof.
- Promotion treats only the pinned witness's exact missing-listener `ValueError` with **zero** matching `/proc/net/tcp` LISTEN sockets as compilation pending. It continues within the pre-existing 300-second deadline. Two sockets, a foreign listener owner and other repeated deterministic failures do not receive this exception. It retains create-only promotion/attestation output and a separate create-only failure receipt.
- Parent support binds each launch to its returned invocation and lease receipt before claiming ownership. It accepts the observed Python-prefixed vLLM argv. Live stop checks invocation, PID, start ticks and cgroup, opens a pidfd, rechecks start ticks, then sends SIGTERM to that **exact process**. It never calls `systemctl stop <name>` on an active unit, so a same-name B cannot be signaled by the stop path. It waits up to 90 seconds for inactive/failed unit, MainPID 0, original PID absent/different start and empty/absent owned cgroup. A cleared terminal InvocationID is allowed only with those independent proofs; turnover or leaked children remains unresolved. Parent must still reconcile GPU, port, TMP and shared lease after stop.

## Frozen files

| File | SHA256 |
| --- | --- |
| `adapters/qatservicev3_tmp.py` | `2c9d6b1578d7c3d8ac2ca0cdfe2172259b326c84c2e128a35ed0744e1ace77c4` |
| `adapters/qatservicev3_activation_site/sitecustomize.py` | `6579e9e73e898ab0e89ac0b4ccf357dfe4507da043e261056185d8b53546348d` |
| `adapters/qatservicev3_launcher.py` | `eeeb36ec08290833fc10e75693229c2dab9090180e67d7f0e2370a0b53176271` |
| `adapters/qatservicev3_attest.py` | `9d1c58445771bf1b7458e2d0c93228571fe261ca1008905371737ec6821a3b06` |
| `orchestration/qatservicev3_promote.py` | `7315437f30a4935183ab2a4a23b31a6f6b0a90285ddd51db8b959f586f67c677` |
| `orchestration/qatservicev3_telemetry.py` | `81cb8d443913eb3734ede55895b4b732de7d480d76680c265bb0368e52e6239e` |
| `orchestration/qatservicev3_eval_parent_support_v1.py` | `644a95b9d979f3de864ee5790c82243a5013206d624ff6ba5c72ab165aa121e4` |
| `configs/qatservicev3_eval_parent_support_plan_v1.json` | `0003b32a45cd0a31f40ae3dfe380e667b177e61a6453ff8d0b2700465f7252a5` |
| `experiments/QATSERVICEV3/manifest.json` | `83b329f1307f7598e65efaa830e2144c8cf477264a2427a55f03b497e1ce0af1` |
| `experiments/QATSERVICEV3/model_full_hash_preflight.json` | `cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843` |
| `tests/test_qatservicev3_eval_v1.py` | `2b1c6b7d8847cb4e61938427a98552a67c178aa415fe394fdec0977702a2431b` |

The parent plan's **10/10** source pins match. Its service manifest hash is the value above. The launcher independently checks its pinned installed/staged source and local model preflight; its CPU dry run passed.

## CPU evidence and remaining gates

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev3_eval_v1 -v`: **7/7 passed**. Cases cover main versus PP initial environment, strict capture rejection, zero-listener compile wait versus duplicate/other failure, four pending compile errors before a successful promotion, Python-prefixed vLLM identity, cleared terminal InvocationID with dead PID/empty cgroup, PID reuse/foreign invocation rejection, success-returned A/current B and timeout/current B unresolved ownership. No test signals a real process.

CUDA-hidden `--dry-run` passed separately for launcher, attestor, promoter, telemetry and parent helper. A fake inactive-unit preflight passed the parent plan and source pins. These are CPU checks; V3's model load, live PP activation, promotion, exact stop, memory use and task success remain **unmeasured**. One service lease is capped at 7,200 seconds with 90-second stop, 300-second promotion, zero swap, three RTX5090s and no Docker slot. Promotion and telemetry are separate CPU/RAM-capped units outside the GPU lease. The parent must perform fresh GPU/host/port/lease admission and independent code review before any launch.

After independent approval, the proposed parent launch and stop entrypoints are `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 grpo_workstation_lab/orchestration/qatservicev3_eval_parent_support_v1.py --execute` and `--stop`. A stopped service also needs the exact-owned V3 TMP cleanup helper and shared lease reconciliation. A promotion result alone does not launch or grade an OpenScience task. No V3 output may be called working until a real bounded run and independent terminal audit pass.
