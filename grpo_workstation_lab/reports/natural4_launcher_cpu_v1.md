# NATURAL4 CPU launch package

**Scope:** prospective, one-token task #5 (`fastapi_14301`) service on physical GPU 0/1/5. No GPU, Docker, systemd unit, lease, task actor, or model-serving request was launched. NATURAL0–3 and shared status/queue files were not edited. The new package is under `experiments/VLLM30V2NATURAL4` and the versioned NATURAL4 adapters, orchestration modules, contract, and package test.

The package rebinds the frozen NATURAL3 one-token prompt/actor to reviewed V5 warmup and clock sources. The launcher source pins the V5 site, staged worker/output modules, hook, tap, warmup source, sampling params, and exact model files. A fresh full-file checkpoint preflight was computed in 11.1 seconds: selected `model.safetensors` SHA256 `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`; receipt SHA256 `ca9ad67809e86a2eee5f735b7b0e9843706cb56369086df5ee84a1b999226fa6`. The manifest and control files use fresh NATURAL4 artifact paths and unit names, including a short private `/tmp/grpo-v2n4-u1000` socket root. The one-token witness remains diagnostic: K=6 binary verifier reward, the zero-variance no-step rule, rank-32 training, and the 32,768 input plus 32,768 output qualification remain separate, unchanged gates.

## Frozen bounds and ordering

`manifest.json` reserves at most 900 seconds on three selected RTX 5090s, 2 GiB free VRAM per GPU, zero Docker slots, and the same 100 GiB disk-free and 32 GiB host RAM reserve as NATURAL3. `external_controls_plan.json` requires `MemorySwapMax=0`, five-second telemetry, a separate exact-unit monitor, an 895-second monitor stop, and exact TMP cleanup only after terminal unit/cgroup reconciliation. The monitor creates the all-PP pre-attestation and resident promotion by 300 seconds; failure or timeout cannot produce promotion. The actor admission gate requires the saved pre-attestation to match a fresh live snapshot, all three resident promotion receipts, selected GPU free reserve, zero cgroup swap/OOM, endpoint/listener identity, and server elapsed at most 500 seconds. Only then may the single actor unit start, with a 360-second cap and no retry. Native finish on all three PP ranks and the post attestor remain required within 30 seconds of the joined token. No task actor is permitted on failed pre-attestation.

The exact internal `_warmup_0_` source-pinned exception suppresses actor request, worker, and terminal receipts; all ordinary external requests still take the strict neutral one-choice raw-logprob path. This comes from the independently reviewed V5 source, with the new witness using the reviewed Linux `clock_gettime_ns(7)` renderer. It is not evidence that the real startup or natural request will complete.

## CPU checks

From the repository root:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_package_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q
```

Observed: **12 tests, OK, 9.689 seconds**. The new five package tests cover fresh output paths and exact argv, all source pins, selected task/budget/control hashes, the reviewed clock render, failed pre-attestation blocking actor admission, and a deliberately changed source pin failing before launch. The seven V5 tests cover exact internal warmup receipt suppression and malformed warmup/ordinary-request behavior. `CUDA_VISIBLE_DEVICES='' ... vllm30_v2_natural4_resident_launcher_v1.py --dry-run` succeeded; it did not create a service or actor. The source-pin tests are CPU checks, not a GPU qualification.

## Exact new bytes

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `configs/vllm30_v2_natural4_contract_v1.json` | `e83ecff879ecf185f1a08336652b8ec2e1e55199142c755f8b90141623fdef6c` |
| `adapters/vllm30_v2_natural4_resident_launcher_v1.py` | `adee1d513f33751bb651ddf2be5cea4dd1be131df392115de8e905b135727441` |
| `adapters/vllm30_v2_natural4_actor_v1.py` | `5b6804fb778c18d2ecbbe6fc74b7b3e8862875ee2c4dc28d924242567267e19f` |
| `adapters/vllm30_v2_natural4_actor_admission_v1.py` | `4cc7afae386fa4cfe4e53d8543706e56dbd4fb21efea0463eefc1326e2ee77d6` |
| `adapters/vllm30_v2_natural4_live_witness_v1.py` | `57e6e4627df3739afba8972e51d88f2d623a393967f05890bcee28daba29ab88` |
| `adapters/vllm30_v2_natural4_tmp_v1.py` | `affb90089a35cb9cfdaa2bad5ae67a85a287ed25035996a0f3efb54d0008a5f7` |
| `orchestration/vllm30_v2_natural4_promotion_v1.py` | `56115f06941a6454afbbe7e04d8fb4e608a1b6f91b84c592eb9e9c734fdfc17f` |
| `orchestration/vllm30_v2_natural4_monitor_v1.py` | `445ab768e05436ba7adbe1e15583d6759e3f501733de9a1a2875689eeaa430fb` |
| `experiments/VLLM30V2NATURAL4/manifest.json` | `2558482db9665907a556ea129910bcbff223b01c4213be495e318ddcc81908df` |
| `experiments/VLLM30V2NATURAL4/model_full_hash_preflight.json` | `ca9ad67809e86a2eee5f735b7b0e9843706cb56369086df5ee84a1b999226fa6` |
| `experiments/VLLM30V2NATURAL4/actor_control_plan.json` | `d59dd790337f9925ef431460b4e9fb113f73c5aedb069740405206a7e296dee3` |
| `experiments/VLLM30V2NATURAL4/live_gates_plan.json` | `f159d69e469b323fa888b74f03055f3c77b31fbece62c884f927b27e5904ae98` |
| `experiments/VLLM30V2NATURAL4/external_controls_plan.json` | `e6043a925d4719dd6f20dffdf34ed225e18d594ec1653c05418f02aaa2f790dd` |
| `tests/test_vllm30_v2_natural4_package_v1.py` | `f393eaf9c4f5c8968a805244968ec9e57b932f62e69e5307d0274bfc9e74d7ff` |

## Open live gates

An independent evaluator must review the exact source and control bytes, including the generated clock-fixed witness and all-PP monitor ordering. The parent must compare value of information with the competing candidate, reconcile current leases/GPU/port/process state, and authorize any fresh GPU lease. A live launch would still need actual V5 startup, pre-attestation, actor admission, natural token/native/HTTP score join, post-attestation, exact stop and cleanup. This CPU package does not authorize a GPU run or claim a K=6 update.
