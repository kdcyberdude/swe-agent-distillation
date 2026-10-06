# Independent source review: recomputed serial BF16 execution v4

## Decision and exact identity

- Status: **source_review_pass_unbound**. No actionable bugs found in the reviewed source/control changes. The three previous reproduced source findings are repaired in this superseding package.
- Approval scope: source correctness and control routing of this exact source90 unbound package only. This grants no execution or GPU launch authority and supplies no downstream numerical/runtime qualification.
- Run ID: `RECOMPUTEDSERIALGPU5`; independent Bugbot review date: 2026-10-01.
- Frozen candidate: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU5/candidate_manifest.json`.
- Candidate manifest SHA256: `574845dba0e01ee3ffd8f566e216444ecec4a1a294420af045b23d1e93605091`.
- Control SHA256: `bcbe7d79aa4c032c16eee9b13b5eadbf31fd8f479c195451b1b3bf746360d6c1`.
- Learner source58 record: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/qat_recomputed_serial_update_v2_cpu_candidate.json`, SHA256 `aa1f7743835dfe72cc8fd0fd2157b7031f9c4782ee1e18b9f79ed61d0d03b940`.
- Snapshot version: `archive_hash_and_runner_head_v2`; actor behavior version: `paired_raw_sampler_alias_seed_v2`; summary version: `all_accepted_rejected_frozen_compactor_identity_v3`.
- All 90 live source files and their candidate archive copies match the complete map below; all original source84 pins are unchanged. The 58-entry learner record/subset and its separate final learner archive match exactly and remain unchanged. Mutable execution manifest bytes equal the frozen candidate.
- Prior reports remain frozen; the previous source84 findings report SHA256 remains `99988144904f8810572c7953153273a6da440c188eb427069b3a115b62df3529`.

## Review and evidence

The complete new producer3, control4, worker4, parent4 and test4 were read. Relevant inherited preparation/capture/compaction, learner serialization/resume and parent/source/resource/ownership gates were inspected in the preceding independent reviews and rechecked through unchanged exact source and numerical bytecode identities. All 90 source/archive files, including external runtime dependencies, were hash-audited. This does not assert a complete line-by-line audit of every external library. The supplied natural-language diff was used because normal tracked diffs omit these untracked additions.

### Previous compactor finding repaired

The actual producer now checks every `summary_chunk`, `summary_chunk_rejected`, `summary` and `summary_rejected` record against the collection's canonical task, original result rollout ID, exact frozen-base policy/checkpoint, QAT base name, quantized precision and base served alias before inherited reconstruction. Actor version/alias remains independently bound, so the resumed actor is accepted with its frozen compactor. Prompt/source hashes, original trajectory coverage, chunk/event IDs, retry/commit chronology and next actor summary continuity continue through the actual inherited deep reader.

All 28 authored summary-kind/identity mutation subcases independently passed. Fourteen additional independent missing-field mutations on actual accepted/rejected chunks also failed as required. The earlier reproduction that used wrong summary task/base/precision/alias is now rejected. The correctly remapped incremental-compaction fixture is accepted and preserves both actor segments and the actual rejected-chunk retry count. These are genuine-shaped synthetic captures, not genuine episodes.

### Previous actor and export findings remain repaired

The newest producer independently rejected changed actor call temperature, seed and served alias plus changed response model identity. Existing paired request temperature/top-p/integer seed, top-k, budget agreement and output-length checks remain present; prior independent source84 checks exercised their additional fault cases.

The unchanged source58 learner still uses its local serializer facade to add top-level rank 32, alpha 64 and the exact base model to the production state before atomic stage publication. The actual tiny CPU BF16 safetensors export is accepted by the unchanged real runner validator, while the original state is rejected. Numerical update/backward/parity/export/resume helper bytecode remains identical to frozen learner v1; shared `json` and old modules are unchanged. Supplemental actual consumer `benchmarks/run_one.py` SHA256: `83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863`; it is outside this package map.

### New version routing and rejection checked

Actual v4 execution reconstruction reaches producer3, accepts matching full records/proof and rejects proof drift or a newly changed summary alias. Prior admission validation was mocked only for the isolated reconstruction postcondition exercise; it supplied no runtime approval. Actual unbound-draft `validate(execution=True)` and parent `launch` both reject before CUDA device setup or controller actions.

Worker execution points to control4, learner2 and parent4. Its actual contextmanager generator resolves learner2 before decoration; parent launch/executor/monitor bind control4; learner/parent admissions paths agree. `_validate` resolves the source58 learner and new episode/prerequisite functions. The inherited reader/prerequisite wrappers retain their original v1 alias and avoid recursive version dispatch. Three independent fresh-process imports succeeded for producer3, control4 and worker4.

## Independent CPU results

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_recomputed_serial_inputs_v4 grpo_workstation_lab.tests.test_qat_recomputed_serial_update_v2 -v
```

All **five tests passed in 0.367 seconds**: three compactor/routing tests, including 28 mutation subcases, and two real tiny-export/metadata-bytecode tests. An additional independent **26-check** exercise passed: four actor faults, fourteen missing summary identities, reconstruction match/proof-drift/summary-guard checks, draft rejection before CUDA/actions, versioned globals routing and three fresh-process imports. No implementation or test edits were made.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/recomputed_serial_execution_v4.py --manifest grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU5/manifest.json --dry-run
```

The actual dry run reported `source_control_draft_only`, `inputs_bound=false`, the exact control digest above, `gpu_admitted=false`, `learner_launched=false`. CUDA remained uninitialized. No full checkpoint loading/hash benchmark, genuine episodes, CUDA operations, real six-rank states, optimizer execution, registry edits, services or leases were used. The author's preserved initial positive-test failure was a fixture chunk/event-ID mismatch, repaired in the frozen candidate; this independent run exercised the final full positive and negative tests.

## Frozen math/state and original-unit controls

BF16 rank32/alpha64 nested QV/norm/MLP/tiled factory, strict six-rank source loader, source casting/distribution and tied embedding/head remain unchanged. Signed K6 segmented loss, per-rollout action normalization, one-real/five-pad scheduling and factor-six collective compensation remain unchanged. CPU activation storage, graph-scoped backward, zero-variance pre-load skip, all-action raw-score parity before backward, finite/nonzero gradients, collective clipping, adapter-only AdamW and frozen-base sentinels remain required. Actual six-rank or long-sequence operation is unqualified.

Raw BF16 adapter tensor/file hashes, export/reload, preparation deduplication and source/base/runtime-bound optimizer/RNG resume remain required. Snapshot archive SHA is independently twice-bound before in-memory normalization of the actual runner's HEAD-only schema; raw hashes/HEAD and conflicting optional SHA rejection remain. Kernel2 prerequisite routing retains numerical/raw tensor/actual efficient forward/recompute/backward trace requirements.

The parent still requires original returned launcher/unit/PID/start ticks/InvocationID/cgroup and complete live/runtime source archive identities, parent-only admission and support readiness, and worker ownership before CUDA. Failure paths preserve artifacts and stop only the exact owner; monitoring retains source/resource/progress/GPU PID checks and terminal cleanup gates. No live service bounds or cleanup were certified here.

## Exact frozen runtime/resource/command contract

```json
{
  "runtime_contract": {
    "kind": "qat_recomputed_serial_update_v1",
    "base_model": "gemma-4-31b-it-qat-w4a16-ct",
    "adapter_dtype": "bfloat16",
    "rank": 32,
    "alpha": 64,
    "group_size": 6,
    "world_size": 6,
    "activation_storage": "cpu",
    "schedule": "one_real_per_round",
    "clip_epsilon": 0.2,
    "kl_coefficient": 0.0,
    "grad_clip_norm": 1.0,
    "base_sha256": "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20",
    "policy_version": "base",
    "next_policy_version": "bf16_serial_u1",
    "learning_rate": 1e-05,
    "maximum_segment_tokens": 32768,
    "backward_only": true,
    "prepared_sha256": null,
    "provenance_sha256": null,
    "resume_state_sha256": null
  },
  "resource_request": {
    "artifact_root": "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU5",
    "physical_gpu_indices": [
      0,
      1,
      2,
      3,
      4,
      5
    ],
    "gpu_uuids": [
      "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
      "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
      "GPU-ef79a5da-b848-4f9d-0757-fef2c475b445",
      "GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7",
      "GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c",
      "GPU-1738707b-dfa6-96df-839a-a291d4272011"
    ],
    "per_gpu_peak_vram_gib_estimate_by_index": [
      23,
      23,
      21,
      21,
      21,
      23
    ],
    "per_gpu_allocator_cap_gib_by_index": [
      22,
      22,
      20,
      20,
      20,
      22
    ],
    "per_gpu_reserve_gib": 2,
    "cpu_threads": 17,
    "host_ram_peak_gib_estimate": 121,
    "host_ram_reserve_gib": 40,
    "docker_slots": 0,
    "ports": [
      29676
    ],
    "disk_free_min_gib": 100,
    "disk_output_quota_gib": 4,
    "timeout_seconds": 7200,
    "timeout_stop_seconds": 90
  },
  "controls": {
    "sample_interval_seconds": 5,
    "ready_timeout_seconds": 60,
    "idle_no_progress_seconds": 600,
    "automatic_retry": false,
    "parent_only_launch": true,
    "main_cpu_quota_percent": 1600,
    "main_memory_max_bytes": 171798691840
  },
  "command": [
    "/usr/bin/env",
    "QAT_LAB_GPU_LEASE=1",
    "CUDA_DEVICE_ORDER=PCI_BUS_ID",
    "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5",
    "OMP_NUM_THREADS=2",
    "MKL_NUM_THREADS=2",
    "PYTHONDONTWRITEBYTECODE=1",
    "/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/recomputed_serial_execution_v4.py",
    "--manifest",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU5/manifest.json",
    "--executor"
  ],
  "learner_command": [
    "/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/torchrun",
    "--nnodes=1",
    "--nproc-per-node=6",
    "--max-restarts=0",
    "--master-addr=127.0.0.1",
    "--master-port=29676",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v4.py",
    "--manifest",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU5/manifest.json"
  ]
}
```

The main/support resource partition remains 16 CPU/160 GiB plus 1 CPU/1 GiB, no swap, 7,200 seconds runtime plus 90 seconds stop, 40 GiB host reserve, 2 GiB per selected GPU reserve, 100/4 GiB disk reserve/output, 5-second sampling, 60-second readiness and 600-second no-progress bounds, without automatic retry. These are source-bound requirements rather than measurements or launch authority.

## Explicit unbound scope and remaining gates

The exact candidate remains `draft_missing_real_inputs_and_review`, `inputs_bound=false`, `prerequisites=null`, `independent_review=null`, in backward-only mode with a 32,768-token ceiling. These are expected draft gaps. This source-review status cannot satisfy the separate execution-review schema or runtime prerequisites.

- Source correctness/control review only; the exact candidate is unbound and this report is not an execution review.
- No GPU launch, actual model/policy parity, training, optimizer, six-rank FSDP state, distributed resume, genuine rollout or target-length qualification.
- CPU fixture checkpoint bytes, server/verifier/capture metadata and episodes are synthetic; actual capture schema and numerical/export helpers were exercised as stated.
- The separate BF16 natural parity entry outside source90 is excluded from this review.

Required before later qualification:

1. New genuine six-episode no-retry preparation with distinct seeds/directories, canonical training task/partition, original result/archive/HEAD/raw neutral actor and frozen compactor captures, binary verifier/image identity and source hashes.
2. Completed exact GEMMATILEDKERNEL2 CUDA tensor/operator/numerical forward/recompute/backward receipts on both physical architecture/dimension cases, plus independent terminal review.
3. Actual loaded typed BF16 zero-adapter natural/raw-score parity and actual six-rank source/base/tensor loading evidence with measured resource bounds.
4. Fresh original-unit/PID/start/InvocationID/cgroup/source/resource admission and parent/support readiness with no conflicting workload.
5. Independent runtime execution review binding exact genuine inputs, runtime controls, prerequisites, candidate package and execution mode.
6. Actual target-length 32k backward qualification before any optimizer attempt; later actual update/export/reload/evaluation and distributed optimizer/RNG resume evidence.
7. Measured terminal process/cgroup/GPU/port cleanup and preserved failure/attempt artifacts.

## Complete frozen source90 map

`Learner` marks the exact unchanged source58 subset, independently bound to the learner source record and separate archive.

| Source path | SHA256 | Learner |
| --- | --- | --- |
| `benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/base.py` | `a6a532a0b2ae19b7ebfb425d73776653ee8d117b3f69778f05e44e67175cfc9d` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/safetensors/torch.py` | `f3f476d1f8c04fe65fa3797426556a0b7afa43f8c4db9db6b799c7cf84748f3d` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/device_mesh.py` | `acccb6b20491160b1d0aa7f0445fd3fd81e3390edeb6f6c32daf02d714c615d8` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py` | `352b8369138d5947dbb968c23db867ecdb1aac808ff7c7d21a529d80414c474d` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/tensor/_api.py` | `e9f8cba648a4ff7288c3e5560e039dd3b16b8820c9d892ec43dd5c7e484c0753` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/torch/optim/adamw.py` | `d0f3a2d889a43b65ed48175900f634bb5a244c8cd79a3f1117dc852ddad4b1e9` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/torch/serialization.py` | `482d589d5164babc3da7b801598665a8d32ef22495bbd04cebcbe3ef808249b3` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py` | `eab49639231cc989d65c04212923eef0ade4aa059b68bcabfe2819007f34e69f` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py` | `53c7229daca9ade4c5df874194448938c1edc925abbc71809f9750dd66381e6f` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py` | `50a737f63d8c778a5597fa34ac139049af921f44958205e3e1c29fe2bae77254` | yes |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py` | `299f43aa238020eee25c1c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7` | yes |
| `benchmarks/resum_context.py` | `397465121605210b0683fc3fcc111ce2d797be681383d5d61cef7d66e87b0c4a` |  |
| `benchmarks/resum_training.py` | `09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7` | yes |
| `benchmarks/task_ids.json` | `6fd3fd0d2d1369fbb13740d7c5520a480018a2c7527e1b9b9677aafddae6fa93` |  |
| `grpo_workstation_lab/adapters/apv3_outlier_trace_v4.py` | `e9a42f5c654c6beb5558d4ca9674f828b64928f0d32ce502054407846eb03eeb` | yes |
| `grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py` | `967cc011f3049e1f3bff5d1a9bf357cffeb3b5ad89e40e5be0c3c6313534f7e7` | yes |
| `grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py` | `e71f0a3825be5498ad269e29b99db3d20176676080c50c3fea3e2ca62bcdfc62` | yes |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py` | `48ad0e2ab0b2d8d7effb192d685156ad9c664bddf3551d191144f5feafb5d4bb` | yes |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v2.py` | `8e0395672c29a13ea080ee5a2571df2a450132845d86001d739673e9bad0d8b3` |  |
| `grpo_workstation_lab/adapters/group_rollout.py` | `91dbc23fb10226b003957032f316a0eedb87c8b4466e98c862e90661521e1efc` |  |
| `grpo_workstation_lab/adapters/learner_suffix_discriminator_v2.py` | `5bcfa6f1caa634fb7408f96d73d0cbf78787c59f72e8b9600bb91ce7add8d8ed` | yes |
| `grpo_workstation_lab/adapters/natural17_bf16_false_v1.py` | `c644a487d503825c6a256cd26e50c1ac7db22bc825330924e332dd7084427845` | yes |
| `grpo_workstation_lab/adapters/natural17_chunked_replay_v1.py` | `2c61098c8a2ae0312025388762999b44a8f97d9c76e73d26189d3c06196aaaad` | yes |
| `grpo_workstation_lab/adapters/natural17_learner_replay_v6.py` | `7cbe6e4c9123dca848a8f3f423230891f3f3421f107f781bf081ed4dd543d7a1` | yes |
| `grpo_workstation_lab/adapters/natural17_recomputed_replay_v1.py` | `f9f57a3081d8cf2567220607fae36377a5a3bd8d2ac9655c78d9dfb6bbad7a5d` | yes |
| `grpo_workstation_lab/adapters/prepare_qat_rollouts.py` | `d8a01f36349e12bd0c87da017f08f1e6ee72f2c846e20a545cdbfe0c09087a16` |  |
| `grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v1.py` | `1066cb4585d8064f79b041f291a1813e0fc166da8eb3ee175b9c76f690b93bcb` |  |
| `grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v2.py` | `ebff2ce4c0843107bba301a0d3bf432560d1071319cda9a331ea21fb6c4e9987` |  |
| `grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v3.py` | `dda8917741d849fa355582d875cbe400e7699b2693a7e192c9391a04735763c9` |  |
| `grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py` | `5c7375ef106dbd268d09f46b4dbf19abcb0d7e0fb480af831a63abfd28316a92` | yes |
| `grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py` | `777ac6402b2e6ddb7f8851eb8610a9facad40bb57b801a23a3a46d5cf130a222` | yes |
| `grpo_workstation_lab/adapters/qat_chunked_qv_policy_v1.py` | `20b46cddcf6dd24cce9d10ff83cb2d4f99d6a505e4c7d6e33b3fc0b3bda5c0de` | yes |
| `grpo_workstation_lab/adapters/qat_chunked_replay_binding_v1.py` | `b98b218dbe125b287570430679207158fef409752dd700f8be46202fa00890a3` | yes |
| `grpo_workstation_lab/adapters/qat_chunked_replay_binding_v2.py` | `a460901e950645158767747595e50b38a7c780e731f27503b3c3a68236bb9990` | yes |
| `grpo_workstation_lab/adapters/qat_full_update.py` | `89703c28f1a499116a03f6035be98ad6f1965c548b8924eb49cd2a0ea84b57ee` | yes |
| `grpo_workstation_lab/adapters/qat_load_probe.py` | `86a35a76872aa1938ad5bbea27c2d4d5ddef402297dfefb29488844a7831c895` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py` | `441993369d1cc7748c9f1c290bdaeff39c9fe827dd8fb4ec726c73ca942a891b` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py` | `74cfe09824994a5cdf8f4266eaf50e11f930da44cef39b538d77911233462e7d` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_replay_binding_v1.py` | `2902b700e0c34e562225d15b0a1222a8d35185bdd3e6cbec9f560704b98c9921` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v1.py` | `bd17f62434b6d7c7b803fde1ab950e3a234a41902fadbabaad77a2d767c960a9` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v2.py` | `4ee7bf22b21bee1d9696d9701f2eb6bd11a9476850525a8ea7049c9c29ec6888` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v3.py` | `7f368332e5778bb96d20f6700c12ec2ab23e1a34679ac2c7f122d0308b10cda7` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v4.py` | `98bb11f8e3242948eb23de71d4c8e080e20778ff3a752b0e026b284a27a95913` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py` | `53d75ca71a43a05e4589f6d2e44d9d5d51e6f746cc8dc57641b22dcb02fb443d` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_update_v2.py` | `041a77b67e67c9b20c6708ea67fc8009b34fe6776e97fa72af1cb6edb66f1120` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v1.py` | `1e1e8b7510368907bbe44b4ce620a7d596fa89f15b897a1e3aa7a1af35161d46` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v2.py` | `5cbeb1846f12d196cac66fd29d0fb5f83319d17996e0d4cfac74ae2717df4c50` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v3.py` | `bcd367fbd45db2e0c01decdf51a953482973a0f9d44e4f94642ac26722f75128` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v4.py` | `109d9024ae16b0b37dbffceab8d2a623de4804dbfeeac670b451dd31ab104f83` |  |
| `grpo_workstation_lab/adapters/qat_serial_segment_schedule_v1.py` | `24e28220b163dc24f98f51ce3fb477e56f4b78202f970866cf0dd2f86e4761b4` | yes |
| `grpo_workstation_lab/adapters/qat_tiled_policy_v1.py` | `42b3c85ed41f86bd8f542ff86ab5e967b42fbcc6c9584cc1e611056263b5ebea` | yes |
| `grpo_workstation_lab/adapters/qat_train.py` | `1dc21907f7b3650f175e1abe66d4a444d9c689f86ef069a127dc6229cfedb31c` | yes |
| `grpo_workstation_lab/adapters/replay_v3_first.py` | `da746c33a8ee7fbe4c9b0ed27dcc89320e480b9715efe21b752ebe452a1a5f64` | yes |
| `grpo_workstation_lab/configs/evaluation_contract.json` | `e4d4dc0609df1e175e379cf8eda220a432b1f7cb51fb885a4e710efb6653d5ab` | yes |
| `grpo_workstation_lab/experiments/NATURAL17RECOMPUTEDREPLAY1/manifest.json` | `c599d70f401e6df33c6f60c2e50abe30e5d90e38c622e9ac1c998f7a47a26ebf` |  |
| `grpo_workstation_lab/inventory/hardware.json` | `bb01a12e6f13fa28616786619a757c857092ace68ebc935d50fad4fe6faa4136` |  |
| `grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v2.py` | `01961c7a4a23b75a6c8745f34c08ff7dfc0c3dcab8c14ee96f6ee6c0bd7fc72d` |  |
| `grpo_workstation_lab/orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` | yes |
| `grpo_workstation_lab/orchestration/natural17_bf16_false_monitor_v1.py` | `d8a30580e323ef41cc97e568b897986b5cded37403e16d63264afd03eb836f4f` | yes |
| `grpo_workstation_lab/orchestration/natural17_chunked_replay_exec_v1.py` | `63002f6b76b647cb89cef4776757ffacae7dfec147eaa73b9677555fc17e95e5` | yes |
| `grpo_workstation_lab/orchestration/natural17_chunked_replay_monitor_v1.py` | `c339d65b76ec65ea5061770179ce76f29fa9fe09b3a05b0495f55e13f7ceacaf` | yes |
| `grpo_workstation_lab/orchestration/natural17_recomputed_replay_exec_v1.py` | `a804bb076ae227b59e6808ba454ddfcd8b9ebafc6c911b75606e0660356bbf46` | yes |
| `grpo_workstation_lab/orchestration/natural17_recomputed_replay_monitor_v1.py` | `fd40c38a3f50f3c2e082c1173687c20b275896b68bbd42621ed3f7e8a0b84d03` | yes |
| `grpo_workstation_lab/orchestration/recomputed_serial_execution_v1.py` | `0f7b4e1941dba7df5c7aad3fe42168bdb19fd4efab0dec560b30e9b832b9d213` |  |
| `grpo_workstation_lab/orchestration/recomputed_serial_execution_v2.py` | `988710733065799dc7dc627baa4e225b3cc3726fedc8e1233904111e421f6562` |  |
| `grpo_workstation_lab/orchestration/recomputed_serial_execution_v3.py` | `0903ff3d941d9da81b1adec89561d4fa1fa4fcc75c05cdc37994557b8b4553e2` |  |
| `grpo_workstation_lab/orchestration/recomputed_serial_execution_v4.py` | `8c25ba7c147742769dfe7381e930db817c0050af79198ee8a0ff6fbbc27ee3e4` |  |
| `grpo_workstation_lab/orchestration/reconcile.py` | `e70cb6d7c131005b8f65972d836cae0ed61bc62a2557f70a6d8691604fac1247` |  |
| `grpo_workstation_lab/orchestration/sample_resource.py` | `c69d7f13119f56cfdbd98ddab874e0edb041c99b33df9ee7a233982a267e2a39` | yes |
| `grpo_workstation_lab/reports/qat_chunked_replay_binding_v1_cpu_candidate.json` | `086426f073538e4d2c73f9f61113ca66d1efb5c2e22216876f111922c7c47020` | yes |
| `grpo_workstation_lab/reports/qat_recomputed_serial_update_v1_cpu_candidate.json` | `a08a6de0fe4232b38a4a8b4d233109dad6cc46845568cae2bec6b6e2d8d69ac0` |  |
| `grpo_workstation_lab/reports/qat_recomputed_serial_update_v2_cpu_candidate.json` | `aa1f7743835dfe72cc8fd0fd2157b7031f9c4782ee1e18b9f79ed61d0d03b940` |  |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v2.py` | `72813ec4ed536a4d31fe7906852cdf56dbcd7e5d36158f8c3b2ffaa53b9cd2b2` |  |
| `grpo_workstation_lab/tests/test_natural17_chunked_replay_v1.py` | `89602e237bcb1be311359abae66a5125d1a996e9d61ce77a8f90b95e3d472d1c` | yes |
| `grpo_workstation_lab/tests/test_natural17_recomputed_replay_v1.py` | `f4d44a327842156f782da973a9561077ff638332ced1df5be4e7fec707a2a282` | yes |
| `grpo_workstation_lab/tests/test_prepare_qat_rollouts.py` | `5776a1e63c201de6874dcae608f00168d39f8733f6875ac301ef5cd850f9ae4c` |  |
| `grpo_workstation_lab/tests/test_qat_chunked_replay_binding_v1.py` | `3b2e4a6d2828d6d7e61ffbb74e7f80bf1109e5a710aa85959d25c70dfcf11fa2` | yes |
| `grpo_workstation_lab/tests/test_qat_loss_entry_cpu_integration_v1.py` | `8b5d90116761962eff6effc51a3ae19c9359c746770620289e9aa2f5d71f6ae1` | yes |
| `grpo_workstation_lab/tests/test_qat_recomputed_mlp_policy_v1.py` | `77c55d40f48e7c2a4d2d7f88d53345c4e8ef6da034d3869b980e852fedecdc73` | yes |
| `grpo_workstation_lab/tests/test_qat_recomputed_qv_norm_policy_v1.py` | `75cbfeeb32831618efc6e35edc1769f556e5387ce916471d3b17a9cfbb99903e` | yes |
| `grpo_workstation_lab/tests/test_qat_recomputed_serial_update_v1.py` | `d58e973f41d8ac17da5e08698c4326d32324e1b61dc52ab226fd5053d6af17be` | yes |
| `grpo_workstation_lab/tests/test_qat_recomputed_serial_update_v2.py` | `9f1368ea9e320c3f2034639c306ba2d6b1198f66db026550443136c6ebc46c24` | yes |
| `grpo_workstation_lab/tests/test_qat_tiled_policy_v1.py` | `c680bb174347f7ce5098f7efc04cf714fa417a0c8d06ec646decbe55c8dbdfd6` | yes |
| `grpo_workstation_lab/tests/test_recomputed_serial_execution_v1.py` | `c32f05b3c42f11a6e18572bf9091e12eb488b2259203b5bf790de860d590e545` |  |
| `grpo_workstation_lab/tests/test_recomputed_serial_inputs_v2.py` | `03f85d4b4eebdb2d5d62fa42012fbdde33a6c5d04763c9ca568d7ad4c6bd306c` |  |
| `grpo_workstation_lab/tests/test_recomputed_serial_inputs_v3.py` | `6fe7c622af7759debb6696f5f1727d32764101d5d4fe449290510353aa8e0f69` |  |
| `grpo_workstation_lab/tests/test_recomputed_serial_inputs_v4.py` | `e78f4dd395b889920af2376cecb9f17b2d3ece741a9d5e9f6f0056ffe098a460` |  |
| `models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja` | `94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413` | yes |
| `models/gemma-4-31b-it-qat-w4a16-ct/config.json` | `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2` | yes |
| `models/gemma-4-31b-it-qat-w4a16-ct/tokenizer_config.json` | `a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200` | yes |

Created exclusively as new immutable source review artifacts; no prior report was overwritten.
