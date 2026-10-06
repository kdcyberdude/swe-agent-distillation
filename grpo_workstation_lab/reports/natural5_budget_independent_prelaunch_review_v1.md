# NATURAL5 independent CPU prelaunch review

**Verdict: FAIL for exact-byte live admission; no GPU lease authorized by this review.** The NATURAL4 terminal-budget issue is corrected as an explicit **estimate**, and the CPU tests/dry-run pass. A remaining source-closure gap allows two live gate executables to change without the runtime monitor checking their recorded hashes. The parent plans a versioned repair and fresh review.

## Verified CPU evidence

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_package_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural5_budget_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q`: **17 tests passed in 9.929 seconds**. This includes six malformed optional `timeout_stop_seconds` values, legacy omission behavior, current manifest/plan hashes, and source-pinned warmup CPU cases.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural5_resident_launcher_v1.py --dry-run`: returned the NATURAL5 artifact path, short private `/tmp/grpo-v2n5-u1000`, PP3 physical GPUs 0/1/5, exact local QAT checkpoint marker, `max_model_len=65536`, rank-32 serving capacity with no adapter loaded, and pinned V5 sources. This did not start a service.
- Compared new launcher, actor, actor admission, live witness, and monitor with their NATURAL4 predecessors using `diff -u`. They retain the archived #5 (`fastapi_14301`) one-token HTTP diagnostic and version their unit/artifact bindings. The actor does not reset Docker, execute a tool, or create a verified episode; zero Docker slots remain appropriate for this scope.
- `orchestration/lease_run.py::systemd_command()` validates an optional integer `timeout_stop_seconds` before artifact or lease creation and leaves command shape unchanged for manifests without the key. NATURAL5 emits `RuntimeMaxSec=900`, `TimeoutStopSec=90`, `KillMode=control-group`, `MemorySwapMax=0`, and the selected CPU/RAM limits. The monitor computes the same service command from this helper and checks it against the launched argv. Support monitor and telemetry command plans now include `MemorySwapMax=0`.

## Budget accounting: corrected, with measurement limit

The NATURAL5 manifest, contract, and external controls state 900 seconds maximum active runtime + 90 seconds systemd stop timeout + a 10-second reconciliation margin = **1,000 seconds estimated terminal reservation**, or **3,000 reserved RTX 5090 GPU-seconds** for three cards. The preceding NATURAL3 unit reported a 90-second stop timeout and used it during cleanup. This is an honest estimate for admission and accounting, not a physical guarantee that a kernel or systemd operation always ends by 1,000 seconds. Parent must measure lease start through terminal cgroup reconciliation, record any overrun, and leave the lease active until verified terminal. The monitor still requests early stop on guard failure, readiness miss at 300 seconds, actor miss at 500 seconds, resource pressure, post-attestation outcome, or 895-second active-runtime fallback. A one-token diagnostic remains useful because NATURAL3 proved three selected QAT residents and localized two subsequent pre-actor setup failures that the V5 CPU patch addresses; one fresh bounded run can test the first real natural token. It cannot qualify K=6 GRPO, compaction, a long context, or an optimizer update.

## Blocking source-closure gap

`experiments/VLLM30V2NATURAL5/live_gates_plan.json` records SHA256 of `adapters/vllm30_v2_natural5_live_witness_v1.py` (`809f87c94ed12441b6460d2576cba2abd5199648614d11e4ac8a5b4d35a50792`) and `adapters/vllm30_v2_natural5_actor_admission_v1.py` (`08289f5a71f9d75f5393546be74356ef5b5ec94275011f62914b001bbc0a711d`). However, `orchestration/vllm30_v2_natural5_monitor_v1.py::bound_launch()` verifies only the **live-gates JSON file hash**; it does not compare those two current source files against the hashes inside the plan. The launcher pins its own direct serving sources but not these two external gate executables. The actor-admission script pins the actor's source, and the witness pins installed/model sources, but neither pins its own bytes. Thus a changed witness/admission executable could be invoked by the monitor/parent while the frozen plan still looks valid. The package test compares the hashes only at test time, not at live invocation.

**Minimum correction:** before the monitor runs either frozen pre/post witness command, verify the current witness source SHA against `live_gates_plan.json`; before parent invokes actor admission, verify that script's current source SHA against the same frozen plan (or add an equivalent check inside a versioned gate). The monitor/parent must fail closed on mismatch, with hashes/commands bound to the fresh manifest and no actor start. Version any changed source/control bytes and request independent rereview. Merely rerunning the CPU test before launch does not protect a later changed executable.

## Exact reviewed hashes

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` |
| `configs/vllm30_v2_natural5_contract_v1.json` | `5128c3288c97707d2baaacb6ece79c54a68def6b8fcdc1fcaa557e49640ef360` |
| `experiments/VLLM30V2NATURAL5/manifest.json` | `357f78032a5bbbf60e6ed3b2e1d7c5039469fe37bf38f1d58334e1d78d8cd47f` |
| `experiments/VLLM30V2NATURAL5/actor_control_plan.json` | `eb2272ddc3206042f77ac4ca55f4b32b03cc96a421ba7c9991d2aa9d1634b326` |
| `experiments/VLLM30V2NATURAL5/live_gates_plan.json` | `8fcf113047019b944a8d4180c5da0ec5f531f1487ad8af125e0a2156714251c5` |
| `experiments/VLLM30V2NATURAL5/external_controls_plan.json` | `27880d0480f61de5582fe6ff73f88dae2202227573ca4b05f6fe022e587c9e74` |
| `adapters/vllm30_v2_natural5_resident_launcher_v1.py` | `119cce7903ad64ea4918c761676b60a834fdda026a01f6736913c050328ba815` |
| `adapters/vllm30_v2_natural5_actor_v1.py` | `55aafc24d8e0369a005278d28e37837a29eec5ad7e71c475accbdc97940e72e6` |
| `adapters/vllm30_v2_natural5_actor_admission_v1.py` | `08289f5a71f9d75f5393546be74356ef5b5ec94275011f62914b001bbc0a711d` |
| `adapters/vllm30_v2_natural5_live_witness_v1.py` | `809f87c94ed12441b6460d2576cba2abd5199648614d11e4ac8a5b4d35a50792` |
| `adapters/vllm30_v2_natural5_tmp_v1.py` | `c4cbff57fab5c248b2cf35453c4ac76180792496ccf0d9ccf36af49d38f1824d` |
| `orchestration/vllm30_v2_natural5_promotion_v1.py` | `301505ab305f6c7d7997a3e52a81c2c2a74158b8840b818e1594bc0b8639a360` |
| `orchestration/vllm30_v2_natural5_monitor_v1.py` | `011f6ce33b4d284c5b1fe3d16d9e91b72042916c83bce5396c6616c936c773bf` |
| `tests/test_vllm30_v2_natural5_budget_v1.py` | `4ee31708115d6504b89cdd5c742cd497cec67fbdef2f6f7d316e36b4c0630f0c` |

No GPU, Docker, systemd unit, or lease was started by this reviewer. Fresh GPU/process/port/RAM/disk reconciliation and parent value-of-information decision remain required after the source-closure repair.
