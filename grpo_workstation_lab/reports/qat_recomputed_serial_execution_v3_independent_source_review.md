# Independent source review: recomputed serial BF16 execution v3

## Decision and frozen identity

- Decision: **source_review_findings_unbound**. Both prior source76 findings are repaired, but an independently reproduced compactor identity gap blocks source approval for this exact source84 candidate. This report grants no execution or GPU launch approval.
- Run ID: `RECOMPUTEDSERIALGPU4`; review date: 2026-10-01.
- Frozen candidate: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU4/candidate_manifest.json`.
- Candidate manifest SHA256: `fa6904100ec5efc50d1ef2b892cc3fca32f1d8df58f84e261455238539602bd7`.
- Control SHA256: `a4c7a9df7f37b8b86247c849a1b9b9369fe6aeec5049f9227453d2795e9efd55`.
- Learner source record: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/qat_recomputed_serial_update_v2_cpu_candidate.json`; SHA256 `aa1f7743835dfe72cc8fd0fd2157b7031f9c4782ee1e18b9f79ed61d0d03b940`.
- Snapshot provenance: `archive_hash_and_runner_head_v2`; behavior provenance: `paired_raw_sampler_alias_seed_v2`.
- All 84 current source files and all 84 candidate source archive files matched the complete map below. All 58 numerical learner files also matched the separately archived final learner snapshot and source record; all original 56 learner pins and all original 76 package pins remain unchanged. The mutable execution manifest was byte-identical to the frozen candidate, and the candidate artifact directory was mode 0700.
- Normal branch/working-tree diffs omit these untracked package additions; review used the explicitly supplied natural-language change description. No implementation, manifest, frozen old source, registry, service, lease or existing review was changed. The previous source76 review remains unchanged at SHA256 `30ae64eb74f6c16dafc32930390dea01b4d00bb4bdd767169617255d1a95b53e`.

## Finding

| Severity | Verified location | Finding |
| --- | --- | --- |
| P1 | `grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v2.py:35` (return to inherited reconstruction at line 51); inherited producer `grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v1.py:98`; guard `grpo_workstation_lab/adapters/prepare_qat_rollouts.py:36` | Summary chunks can name the wrong task, base model, precision and served alias while preparation still reports learner compatibility. |

### Bind every accepted and rejected summary chunk to the frozen compactor

The new producer explicitly filters requests to `request_kind == "agent"` and validates actor identities/sampling/budgets only. It then invokes inherited `_collect`, whose `segments_from_capture` call supplies no `task_id` or `rollout_id`. The inherited deep reader repeats the same identity-free reconstruction. `_check_chunk_request` verifies a frozen-base policy label and checkpoint label, but enables task/rollout/base/precision/served-model checks only when `task_id` is non-null. Thus the exact producer accepts summary requests that explicitly contradict the frozen compactor identity claimed by collection/result metadata. The v3 execution reconstruction at `qat_recomputed_serial_execution_v3.py:55` uses this same producer, so exact proof/record equality cannot detect this omitted constraint.

Independent reproduction used the actual v3 six-capture fixture in a temporary tree and replaced its first episode with a valid two-actor-call, incremental-compaction trace. Prompt/source text hashes, original trajectory coverage, accepted/rejected chunk chronology, events, committed summary and next actor prompt were consistent. Actor captures retained the correct neutral sampler, integer seed, alias/response model and budgets. The collection/result hashes were recomputed. The valid trace was first accepted. Then every summary chunk/rejected chunk was changed to:

```json
{"task_id":"unrelated-task","policy_base":"unrelated-base","policy_precision":"bf16","served_model":"trainable-actor-alias"}
```

Their frozen-base policy/checkpoint labels and complete source/prompt/event chain were retained. The actual producer accepted the mutated six-record group and set `learner_compatible=True`. Separately calling the existing `_check_chunk_request` with the real task/rollout identity rejected the same identity mutation:

```text
valid_compacted_capture_accepted 6 True incremental
wrong_compactor_model_precision_task_accepted 6 True
identity_enabled_chunk_guard_rejects Frozen compactor task/model identity differs
```

The fixture mocked only base/archive bytes and metadata/HEAD, and used synthetic capture/verifier/server records; no genuine episodes or model weights were read. This proves a schema guard gap, not actual serving or numerical evidence. The supplemental compaction fixture was `grpo_workstation_lab/tests/test_prepare_qat_rollouts.py`, SHA256 `5776a1e63c201de6874dcae608f00168d39f8733f6875ac301ef5cd850f9ae4c`, outside the 84-entry package.

Fix this in a superseding frozen version by binding all accepted/rejected summary requests to the canonical task and original rollout, exact frozen QAT base, quantized precision, frozen summary checkpoint and base served alias, while preserving the actor's independent version/alias. Add an actual producer regression with a genuine-shaped compacted capture and individually changed summary task, rollout, base, precision and alias. Do not simply enable the old capture function's hard-coded base-actor check for a resumed actor; keep the resumed actor identity checks correct. Preserve frozen source58/source84 and old review artifacts.

## Independent checks of the repaired findings

1. **Original actor metadata gap repaired.** The real producer now rejects call temperature/top-p/seed/top-k faults, paired request temperature/top-p/seed faults, wrong call/request/response aliases, differing captured output budgets and output exceeding the budget. Independent extras included boolean/float seeds, request alias drift, changed request budget and oversized completion; all were rejected. Existing schema, partition, grader, source, archive/HEAD and no-retry reconstruction still executes after those checks.
2. **Original export/consumer gap repaired.** The exact AST argument of the production v1 training-state serialization was evaluated through the serializer facade actually bound to v2 `update`. Exactly three keys were added: top-level rank 32, alpha 64 and the expected base model name; all original state fields stayed equal. The actual tiny BF16 safetensors export passed the unchanged real runner validator; the original state failed. Supplemental actual consumer `benchmarks/run_one.py` SHA256: `83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863`. This consumer is outside the 84-entry map.
3. **Serializer/import binding checked.** All original learner-defined functions retain identical numerical/helper/update/resume bytecode, now bound to the v2 learner globals and source58/admission paths. Shared `json` and frozen original module are unchanged; ordinary event/config JSON is unchanged. Three separate fresh CPU processes successfully imported producer2, learner2 and worker3, covering the cold-import paths repaired after the author's two preserved failures.
4. **Actual worker instrumentation checked.** The generator underlying `measured_calls` is bound to the new learner before decoration; installed wrappers capture that learner's actual original backward function and are restored on context exit. Worker execution points to learner2/control3/parent3; launch/executor/monitor point to control3; parent and learner admissions paths agree. The reader/prerequisite wrappers resolve the original v1 alias and therefore avoid recursive v2 dispatch.
5. **Full reconstruction gate checked.** Using actual synthetic producer output, isolated v3 reconstruction accepted matching records/proof and rejected drift in either whole proof or records. Only the prior admission validator was mocked for this isolated postcondition test; no runtime admission was asserted. This gate does not repair the omitted compactor identity constraint above.

## CPU commands and results

Independent targeted invocation:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qat_recomputed_serial_update_v2 grpo_workstation_lab.tests.test_recomputed_serial_inputs_v3 -v
```

All **five tests passed in 0.054 seconds**. An additional independently constructed **16-check** CPU exercise passed for request/call faults, strict reconstruction matching/drift, exact production serialization and worker/controller/function routing. Three fresh-process cold imports passed. The additional compaction exercise reproduced the blocking finding above. `torch.cuda.is_initialized()` remained false. No CUDA operations, genuine episodes, full checkpoint loads/hash benchmarks, six-rank states, leases, services or registry changes were used.

Actual v3 controller dry run:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/recomputed_serial_execution_v3.py --manifest grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU4/manifest.json --dry-run
```

It returned `source_control_draft_only`, `inputs_bound=false`, the exact control digest above, `gpu_admitted=false` and `learner_launched=false`. This is correct draft rejection/readiness behavior, not an execution approval.

## Review scope and unchanged numerical/control gates

The complete newly added implementation/test files were read. Frozen core numerical learner, typed loader, producer and control/worker/controller paths had been independently read and exercised in the prior source76 review; this review rechecked the relevant capture/compaction, serialization, math/resume and readiness paths plus exact unchanged byte/source identities. Every source/archive hash in the package was audited; this does not claim every line of the external runtime libraries was independently audited.

- Frozen BF16 rank32/alpha64 nested QV/norm/MLP/tiled factory, tied embedding/head, strict six-rank source loader and casting/distribution remain unchanged. Actual source model values or distributed FSDP loading were not qualified.
- K6 signed segmented loss, action-count normalization, one real owner plus five zero-advantage pads and factor-six reduction compensation remain unchanged. CPU activation storage, graph-scoped backward, zero-variance pre-load skip, raw-score parity before backward, finite/nonzero gradients, adapter-only AdamW and frozen-base sentinels remain required.
- Raw BF16 tensor/file checksum, export/reload, preparation deduplication and source/base/runtime-bound optimizer/RNG resume remain required. CPU metadata/export evidence gives no distributed resume or actual optimizer qualification.
- Snapshot archive digest is independently twice-bound before in-memory normalization of the runner's HEAD-only result schema; raw file hashes and conflicting optional runner SHA rejection remain. Kernel2 prerequisite rerouting retains the frozen raw tensor/numerical/actual efficient forward/recompute/backward trace gates. Its prelaunch source review does not supply terminal CUDA evidence.
- Original returned launcher/unit/PID/start ticks/InvocationID/cgroup/source archive identity, parent-only readiness, support monitor admission, worker ownership before CUDA and failure-preserving exact-owned cleanup remain inherited from the frozen parent controller. Their actual service/resource state has not been certified in this CPU review.

## Exact frozen runtime/resource controls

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
    "artifact_root": "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU4",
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
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/recomputed_serial_execution_v3.py",
    "--manifest",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU4/manifest.json",
    "--executor"
  ],
  "learner_command": [
    "/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/torchrun",
    "--nnodes=1",
    "--nproc-per-node=6",
    "--max-restarts=0",
    "--master-addr=127.0.0.1",
    "--master-port=29676",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v3.py",
    "--manifest",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU4/manifest.json"
  ]
}
```

The main/support partition remains 16 CPU/160 GiB plus 1 CPU/1 GiB, no swap, with 7,200 seconds runtime and 90 seconds stop for the main unit. Host reserve is 40 GiB; selected GPU reserve 2 GiB; disk reserve/output bound 100/4 GiB; monitor sampling 5 seconds, ready bound 60 seconds, progress bound 600 seconds; no automatic retry. These are source-bound requirements, not live measurements or authorization.

## Expected unbound gaps and residual gates

The frozen manifest remains `draft_missing_real_inputs_and_review`, `inputs_bound=false`, `prerequisites=null`, `independent_review=null`, with backward-only mode and a 32,768-token ceiling. Missing genuine inputs and runtime evidence are expected explicit draft gaps. The reproduced compactor identity defect independently prevents source approval.

After a new source package fixes that defect, a future execution review still requires genuine six-episode no-retry preparation with canonical training task/partition, distinct seeds/directories, actual binary verifier/image identity, original archive/HEAD and explicit raw neutral actor plus frozen compactor capture; exact source-bound completed Kernel2 CUDA receipts on both architecture/dimension cases; actual loaded BF16 natural/raw-score zero-adapter parity; actual six-rank model/tensor load and resource receipts; fresh original-unit admission/readiness; and measured terminal cleanup. Actual independently qualified target-length 32k backward must precede an optimizer attempt. Actual update/export/reload/evaluation and distributed resume remain separate evidence requirements. The new BF16 natural parity entry being prepared outside this map was not reviewed or included.

This report does not satisfy any GPU, policy, model, optimizer, training, distributed resume, FSDP, genuine rollout or target-length qualification gate.

## Complete frozen source84 package map

`Learner` marks the exact 58-entry numerical learner subset, separately archived and bound by the source record.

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
| `grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py` | `53d75ca71a43a05e4589f6d2e44d9d5d51e6f746cc8dc57641b22dcb02fb443d` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_update_v2.py` | `041a77b67e67c9b20c6708ea67fc8009b34fe6776e97fa72af1cb6edb66f1120` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v1.py` | `1e1e8b7510368907bbe44b4ce620a7d596fa89f15b897a1e3aa7a1af35161d46` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v2.py` | `5cbeb1846f12d196cac66fd29d0fb5f83319d17996e0d4cfac74ae2717df4c50` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v3.py` | `bcd367fbd45db2e0c01decdf51a953482973a0f9d44e4f94642ac26722f75128` |  |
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
| `grpo_workstation_lab/orchestration/reconcile.py` | `e70cb6d7c131005b8f65972d836cae0ed61bc62a2557f70a6d8691604fac1247` |  |
| `grpo_workstation_lab/orchestration/sample_resource.py` | `c69d7f13119f56cfdbd98ddab874e0edb041c99b33df9ee7a233982a267e2a39` | yes |
| `grpo_workstation_lab/reports/qat_chunked_replay_binding_v1_cpu_candidate.json` | `086426f073538e4d2c73f9f61113ca66d1efb5c2e22216876f111922c7c47020` | yes |
| `grpo_workstation_lab/reports/qat_recomputed_serial_update_v1_cpu_candidate.json` | `a08a6de0fe4232b38a4a8b4d233109dad6cc46845568cae2bec6b6e2d8d69ac0` |  |
| `grpo_workstation_lab/reports/qat_recomputed_serial_update_v2_cpu_candidate.json` | `aa1f7743835dfe72cc8fd0fd2157b7031f9c4782ee1e18b9f79ed61d0d03b940` |  |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v2.py` | `72813ec4ed536a4d31fe7906852cdf56dbcd7e5d36158f8c3b2ffaa53b9cd2b2` |  |
| `grpo_workstation_lab/tests/test_natural17_chunked_replay_v1.py` | `89602e237bcb1be311359abae66a5125d1a996e9d61ce77a8f90b95e3d472d1c` | yes |
| `grpo_workstation_lab/tests/test_natural17_recomputed_replay_v1.py` | `f4d44a327842156f782da973a9561077ff638332ced1df5be4e7fec707a2a282` | yes |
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
| `models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja` | `94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413` | yes |
| `models/gemma-4-31b-it-qat-w4a16-ct/config.json` | `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2` | yes |
| `models/gemma-4-31b-it-qat-w4a16-ct/tokenizer_config.json` | `a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200` | yes |

Created exclusively as a new immutable artifact; no preexisting report was overwritten.
