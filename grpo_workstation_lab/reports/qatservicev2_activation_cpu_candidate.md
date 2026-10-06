# QATSERVICEV2 scoped activation CPU candidate

**Status: frozen CPU candidate for independent review. No GPU/model service, Docker task, or support unit was launched.** This version repairs the [QATSERVICEV1 independent prelaunch blocker](qatservicev1_independent_prelaunch_review_v1.md): the unchanged pinned V2 activation requires a private `GRPO_LAB_CAPTURE_DIR`, but OpenScience evaluation calls at temperature 0 would be rejected if the strict training-token tap saw that variable.

The new evaluation-only `sitecustomize.py` checks the exact QATSERVICEV2 artifact/import/capture directories and systemd invocation, temporarily supplies `GRPO_LAB_CAPTURE_DIR` while calling the **unchanged** `vllm30_v2_activation_v5.activate()`, removes it before staged vLLM code imports, and writes a private create-only per-PID scope receipt. Its stable inherited variable `GRPO_LAB_QATSERVICEV2_ACTIVATION_CAPTURE_DIR` repeats this sequence in each child Python process. The source-pinned staged worker and output processor call the strict token tap only when `GRPO_LAB_CAPTURE_DIR` is present. The selected-resident and zero-adapter request hooks remain enabled. Neither installed vLLM nor the primary GRPO activation/tap sources were modified.

The service launcher, private TMP helper, attestor, 300-second promotion monitor, telemetry wrapper, private full-hash preflight, and 7,200-second GPU/port/host resource manifest are all versioned under QATSERVICEV2. The attestor now requires a matching private evaluation scope receipt for the live frontend and each of the three PP workers and checks each process's initial `PYTHONPATH` and activation variable while rejecting any inherited strict capture variable. The NATURAL14 selected-resident, installed-source, worker/cgroup and checkpoint-slice checks remain. This is an OpenScience **evaluation-only** service: no token from it qualifies for GRPO behavior-density replay, and the configured 65,536 context is not a tested 32,768-input plus 32,768-output call.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qatservicev2_cpu grpo_workstation_lab.tests.test_qatservicev2_activation_cpu -q
Ran 11 tests in 6.437s — OK

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qatservicev2_launcher.py --dry-run >/dev/null
exit 0

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qatservicev2_attest.py --dry-run
exit 0; manifest SHA d349728c5d031db6fce34ed54323126b4f09e0e19ac012a44d417cb6806bb256

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/qatservicev2_promote.py --dry-run
exit 0; 300-second promotion cap

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/qatservicev2_telemetry.py --dry-run
exit 0; pinned 10-second resource sampler
```

The positive test starts the pinned benchmark Python with the scoped site and actually imports the staged `vllm.v1.worker.gpu.model_runner`; activation and staged-import receipts are recorded, and the strict capture variable is absent inside the process. A child Python process repeats activation and suppression. Negative subprocess tests exit 86 for inherited strict capture, wrong capture binding, and missing import/resident directories. The inherited service tests reject wrong frontend PID, wrong GPU worker, wrong selected checkpoint slice, and service turnover. These are CPU tests, not evidence that a real OpenScience task or model request has finished.

Frozen SHA256:

| File | SHA256 |
|---|---|
| `adapters/qatservicev2_launcher.py` | `29b425978d334ab16e5efd1053e6b2da08f3516e072f9ee54209b742aff09b4e` |
| `adapters/qatservicev2_tmp.py` | `9870e33a651378553f12c7d78c1cc15e274c37bc7ede2e14d0fe80e70645aa4d` |
| `adapters/qatservicev2_attest.py` | `3964e797304198d15e439f1d7a6b2a7fecacb4578802dc20653d5aa5c5d7a5cc` |
| `adapters/qatservicev2_activation_site/sitecustomize.py` | `4a6a1693a5eb89b4cdfa7da610bfe0027521c40f184dfa94580c3f460ac9077d` |
| `orchestration/qatservicev2_promote.py` | `560e701bfc78e0b71eb73135b4b520e69d5639bc887845f6b60e1d72d9f81fdf` |
| `orchestration/qatservicev2_telemetry.py` | `304587a99ec7b7046582c5dad82a9d35958e313e723f9818a40a28d1206f7ef6` |
| `tests/test_qatservicev2_cpu.py` | `3cb40a581a98d889ac519dc64fcdd6b0ba39d4157ebb64639f14b678b4d7a815` |
| `tests/test_qatservicev2_activation_cpu.py` | `516e4daae15855559944756d2cbe1d3cf56178caf549d7d37fca0ab6982459ec` |
| `experiments/QATSERVICEV2/manifest.json` | `d349728c5d031db6fce34ed54323126b4f09e0e19ac012a44d417cb6806bb256` |
| `experiments/QATSERVICEV2/model_full_hash_preflight.json` | `cedf102a42a59e63d73fbe9db6075ccc1173218acb825078f7cb62ebefc7f843` |

**Remaining dependencies:** independent prelaunch review; a parent-owned support launcher or equivalent exact invocation receipts for promotion/telemetry timeout-after-start races; fresh GPU/CPU/RAM/port/Docker reconciliation; and a separately versioned OpenScience task manifest/adapter binding to QATSERVICEV2. The previously frozen OpenScience v5 manifest names QATSERVICEV1 and cannot be silently pointed at V2. Parent alone may admit the first live service and task. On any failure, stop only exact owned service/support units, prove cgroup/GPU/port clearance, clean only QATSERVICEV2's private TMPDIR, and reconcile leases. The V1 source and strict GRPO path remain untouched.
