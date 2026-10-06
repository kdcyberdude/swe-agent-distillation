# QATSERVICEV1 persistent service CPU candidate

**Status: CPU candidate for independent review. No GPU, model service, Docker task, or support unit was launched by this implementation agent.** The exact copied full-checkpoint hash preflight is staged in the private `experiments/QATSERVICEV1` directory; no weight file was copied or rehashed. The candidate is a bounded service dependency for the separately frozen OpenScience v5 first task, not a GRPO rollout or 65,536-token execution result.

The launcher uses the independently reviewed NATURAL14 serving argv on the exact local Gemma 4 31B QAT W4A16 checkpoint: PP3 physical RTX5090 GPUs 0/1/5, port 8023, configured 65,536 total context, disabled async scheduling, base adapter state with rank-32 serving capacity, `raw_logprobs` mode, and pinned vLLM/model/source bytes. Its shared manifest reserves those exact GPU UUIDs, eight CPU threads, 32+32 GiB host RAM, 27.5+2 GiB per selected GPU, port 8023, no Docker slot, zero systemd swap, a 7,200-second active cap and 90-second stop cap. No monitor automatically stops it after one request. The distinct OpenScience v5 lease reserves one Docker slot, no GPUs or port, and must overlap only while this service's exact invocation remains active.

**Necessary serving distinction:** NATURAL14's optional strict token capture rejects OpenScience's existing temperature-0 calls without requested log probabilities; its source requires neutral temperature 1 and log probabilities. This service omits only `GRPO_LAB_CAPTURE_DIR`, which disables that per-token tap in the staged vLLM worker/output processor. The selected-resident and zero-adapter request hooks remain enabled. Thus it can be tested for OpenScience evaluation transport and QAT identity, while no generated token from it may be promoted to the GRPO behavior-probability training contract. The OpenScience smoke remains three model steps and 2,048 output tokens per call, not the requested 32,768+32,768 stress qualification.

The promotion monitor has a 300-second cutoff and does **not** stop the service. It calls the source-pinned NATURAL14 witness with a process-local QATSERVICEV1 unit/cgroup binding, verifies the service's exact lease, frontend PID, three GPU workers, private activation/import/resident receipts, selected checkpoint tensor slices, QAT compressed-tensors/Marlin metadata, source hashes, exact config and 0600 full-hash preflight. It checks a second live process snapshot and one resource sample before writing a create-only promotion record and then a create-only `pre_request_attestation.json`. The latter contains the `server_config_sha256` and other fields demanded by frozen OpenScience v5. A partial write before the final attestation leaves v5 closed; parent must inspect promotion and terminal state. If three ready attempts fail identically or 300 seconds pass, it writes `promotion_failure.json` and exits failed for parent-owned shutdown. Existing `sample_resource.py` is pinned by the thin telemetry wrapper at a 10-second interval.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev1_cpu -v
Ran 5 tests in 0.001s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qatservicev1_launcher.py --dry-run
exit 0; exact model/PP3/port/context/rank32/no-async argv, capture disabled, resident enabled

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qatservicev1_attest.py --dry-run
exit 0; exact service source and preflight pins

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/qatservicev1_promote.py --dry-run
exit 0; 300-second cutoff, manifest SHA 0163bfdc99d0fe4cbb711ed42f406eda2c47e43a91520fb366c27b2725d1d77a

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/qatservicev1_telemetry.py --dry-run
exit 0; pinned shared sampler, 10-second interval
```

The five fault tests reject a wrong frontend PID, a foreign/missing GPU worker, a wrong selected checkpoint source, and service turnover between live snapshots. They also confirm the exact NATURAL14 serving argv, bounded manifest, disabled strict capture, and enabled resident hook. Tests are CPU mocks; real OpenScience temperature-0 serving and multiple sequential native requests remain unverified.

Frozen SHA256:

| File | SHA256 |
|---|---|
| `adapters/qatservicev1_launcher.py` | `5b3637a442741c4162baff05c00adcc1b78c44cf1e58dc46c9a123e46d2236bf` |
| `adapters/qatservicev1_tmp.py` | `29d39705d3e22776ad25d3c61156bd5475f81413fe088f38ca4619b27736572a` |
| `adapters/qatservicev1_attest.py` | `78855cdefe3bc761f8a5326beff8abe99c9ca060e91c9712c3e15f3719aeeeae` |
| `orchestration/qatservicev1_promote.py` | `c9d855c110186d9013aaa785288ec5288931c7d12d797b24e3f56872677b8029` |
| `orchestration/qatservicev1_telemetry.py` | `d92f2b68e85712f13e60940b8588bd22211af89dede5dcfa9f4554957f20cc5a` |
| `tests/test_qatservicev1_cpu.py` | `f199816529f9482dd4e42c528037075eb2809715ec482507f9d9fcd9221fe1ff` |
| `experiments/QATSERVICEV1/manifest.json` | `0163bfdc99d0fe4cbb711ed42f406eda2c47e43a91520fb366c27b2725d1d77a` |
| `experiments/QATSERVICEV1/model_full_hash_preflight.json` | `cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843` |

Parent-only launch sequence after independent prelaunch PASS and fresh resource reconciliation:

1. Use the existing shared lease launcher on the exact `experiments/QATSERVICEV1/manifest.json`, saving returned unit/invocation identity. The launch source snapshot and systemd cap are managed by `orchestration/lease_run.py`. No service may run before checking GPU UUID/headroom, port, active leases, RAM/disk, preflight stat, source hashes, and unrelated GPU6 processes.
2. Start the versioned telemetry wrapper in a separate bounded parent-owned user unit, with its own saved invocation and terminal cleanup. Start the promotion monitor in a separate bounded parent-owned user unit with `RuntimeMaxSec=360`; require its success, matching promotion/attestation SHA, exact service invocation, and current live selected GPU/port identity. Parent must stop only exact owned units on any failed support launch or promotion. Do not admit OpenScience v5 from an attestation file alone.
3. After fresh Docker-slot/host-headroom checks and independent v5 review, launch its one-slot shared manifest while this exact service remains active with at least 3,690 seconds left. The v5 wrapper re-attests service and task leases before Docker and around the episode. Parent should inspect the real task verifier and cleanup before scoring any result.
4. Stop the exact QATSERVICEV1 service, promotion and telemetry units after the task or on resource pressure, confirm their cgroups/port/GPU processes terminal, then run `adapters/qatservicev1_tmp.py --cleanup` on only its private owned TMPDIR and reconcile the shared lease. Keep unrelated GPU6 jobs and Docker containers untouched.

The launch/support commands above are a parent execution contract; none were run here. A parent support-launch helper or equivalent exact invocation receipts must be reviewed before live startup, because a timed-out `systemd-run` can still have created a support unit. A service that loads successfully is not proof that OpenScience requests finish, nor that the user-requested combined context case works.
