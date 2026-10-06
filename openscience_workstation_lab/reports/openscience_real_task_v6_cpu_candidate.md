# OpenScience real task V6 CPU candidate

**Pending independent prelaunch review and a live QATSERVICEV2. No GPU, Docker, model request, or systemd unit was started.** V6 is a narrow versioned copy of the frozen V5 first-task runner with its manifest rebound to `QATSERVICEV2` and the canonical task #9 `fastapi_14492`. It retains the native OpenScience binary, seven isolated mounts, one bounded Docker slot, existing SRE verifier, exact-owned cleanup, and per-request live service checks.

The V6 gate requires exact service ID `QATSERVICEV2`, model path and alias, PP3/port 8023, 65,536 context, rank-32 LoRA capacity, `--no-async-scheduling`, a V2 server-config experiment ID, and an attestation whose service-manifest SHA matches the actual manifest. It also checks the current systemd invocation, frontend PID/start time, PP workers and GPU UUIDs, selected resident model slices, listener ownership, checkpoint full-hash preflight, shared service lease, and its own one-slot task lease. The live service is rechecked around requests and must have enough remaining capped lifetime to cover the bounded task. The V2 service is evaluation-only; these task calls do not provide GRPO behavior-policy densities.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_run_one_openscience_v6 -q
Ran 15 tests — OK
```

The added negative tests reject a wrong service version and an asynchronous serving config before Docker. The other tests cover one-slot lease, service turnover, timeout headroom, seven mounts and isolation, exact-owned cleanup, and verifier invocation. A static runner dry-run cannot finish until V2 creates a live `server_config.json`; attempting it now fails with `FileNotFoundError` for that expected absent file. No real task outcome or pass rate is claimed.

Frozen SHA256:

| File | SHA256 |
|---|---|
| `adapters/openscience_live_qat_v6.py` | `9ac2e24cf3fc39b97ea083db47ddac7ae07f4ff46b1f8c1b44ae124669529d2a` |
| `adapters/run_one_openscience_v6.py` | `8b97c64552a34bb2cc7bafa3f4f96012ab50763a1eb207da41e7b889477b0c35` |
| `tests/test_run_one_openscience_v6.py` | `c0358410b0f8ca0aa72107b1079b6804fe967b42874009df7ed125801e18ac69` |
| `configs/openscience_real_task_v6_lease_candidate.json` | `21dc6fee5dbda9fbc3bdac1c121e5e48f5960080de7271efb2a021c27e1a2bc5` |

After independent review, the parent should launch and promote the separately leased V2 service, inspect exact live receipts and remaining time, then admit the V6 manifest with the existing `lease_run.py`. V5 and QATSERVICEV1 remain frozen and unmodified.
