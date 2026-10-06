# Independent source review: recomputed serial BF16 execution v2

## Decision and exact identity

- Decision: **source_review_findings_unbound**. The exact candidate has two reproduced source integration blockers. Source approval is withheld. This report supplies no execution or GPU launch approval.
- Run ID: `RECOMPUTEDSERIALGPU3`.
- Frozen candidate: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU3/candidate_manifest.json`.
- Candidate manifest SHA256: `18bcb375ff94179214c4688ef7ae9b6dcc7f63bf7c7942712f9396cd00d0e2d3`.
- Control SHA256: `dae80fdd5d360823667bd5f8e1af1ac36ee03f64cffa164725e1a7a9dcfb0c7a`.
- Snapshot provenance version: `archive_hash_and_runner_head_v2`.
- Review date: 2026-10-01; independent Bugbot review requested by the parent agent on the user's authorization.
- The mutable execution manifest was byte-identical to the frozen candidate when checked. All 76 current package files and all 76 corresponding candidate archive files matched the complete map below; the 56 learner pins are an exact subset.
- Normal branch/working-tree diffs omitted the untracked experiment package. Review used the parent's explicit natural-language added-file/dependency description. Implementation, manifests, frozen v1 sources, previous reports and operational state were not edited.

## Findings

| Severity | Verified location | Finding |
| --- | --- | --- |
| P1 | `grpo_workstation_lab/adapters/prepare_recomputed_serial_rollouts_v1.py:92` (delegation at lines 98–101 and 134); inherited check `grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v1.py:208` | Contradictory actor sampler and served-model metadata are accepted as learner-compatible captures. |
| P2 | `grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py:379`; consumer `benchmarks/run_one.py:871` | The production BF16 export omits three top-level fields required by the real updated-policy rollout runner, blocking the next rollout cycle. |

### P1: bind the actual actor captures, including sampler and alias

The producer verifies neutral sampling and the serving alias only in top-level `result.json` (lines 71–81). Its actual call/request reconstruction and deep validation do not bind each actor capture's alias and sampler to those values. The inherited deep check binds policy/task/checkpoint and `top_k=0`, but checks temperature/top-p only on the request, and checks neither the call's temperature/top-p/seed nor either actor row's `served_model`. The request seed is also not cross-checked against the original episode seed. Therefore contradictory raw capture metadata can reach `learner_compatible=True`, despite the advertised neutral, same-actor capture contract.

Independent reproduction used the existing six-capture CPU fixture in a temporary tree, then called the actual producer `collect`. The first actual call was modified to `sampling={"top_k":0,"temperature":0.7,"top_p":0.5,"seed":999}`, with `served_model="unrelated-actor-alias"`. Its corresponding actor request received the same wrong served alias while retaining neutral request temperature/top-p and the top-level result retained its correct neutral sampler/alias. File/proof hashes were recomputed by the actual producer. The base/archive SHA and snapshot/metadata fixtures were mocked solely to avoid reading real model weights or requiring real episodes; capture parsing, preparation and the deep reader were actual candidate code. The observed result was:

```text
nonneutral_call_sampler_and_wrong_served_alias_accepted 6 True
```

This demonstrates contradictory schema acceptance, not a genuine episode or numerical qualification. Reject contradictory or missing actor sampler/alias/seed fields, bind both request and call to the collection's serving alias and episode seed, and add negative regressions for independently changed call fields, request fields and response model identity as appropriate to the actual capture schema. Preserve the frozen v1 source by implementing the stricter producer/reader in a superseding source-bound version.

### P2: match the actual updated-policy consumer's export schema

The learner's production `training_state.json` serialization (lines 379–386) puts rank, alpha and base model inside `contract` but does not emit top-level `rank`, `alpha` or `base_model`. The actual runner's `validate_qat_updated_policy` requires `state.rank==32`, `state.alpha==64` and `state.base_model=="gemma-4-31b-it-qat-w4a16-ct"` (lines 871–879), and invokes that validator before starting a non-base QAT rollout. Every export from this serialization is rejected even when its real BF16 adapter tensor/file hashes, policy version, local serving configuration and base hash are otherwise correct. The current draft is backward-only, so this bug appears when the frozen numerical learner is used for its intended optimizer/export/next-rollout path rather than the present backward-only run.

Independent reproduction extracted the exact production serialization dictionary from its AST and evaluated it against fixture metadata. The actual candidate `save_adapter` wrote real random CPU BF16 adapter tensors, config and checksums from the tiny policy fixture. The actual runner validator function was compiled from its source AST and run against that export and a temporary dummy base file, a valid bounded local rank-32 LoRA configuration, and matching policy/hash fields. It rejected the export. Adding only those three missing fields to the temporary fixture state caused the same actual consumer to accept it:

```text
exact_bf16_export_rejected_by_actual_runner QAT rank, base, version, or adapter tensor provenance differs
missing_actual_runner_fields ['rank', 'alpha', 'base_model']
same_cpu_export_with_only_three_metadata_fields_added_accepted True
```

Emit the actual consumer-required fields in a new learner version, retaining the nested resume contract and all existing tensor/file/base identity checks. Add a regression using the production serialization and actual runner validator. Do not change the frozen v1 package or weaken the runner's provenance guard. The supplemental actual consumer inspected for this finding, `benchmarks/run_one.py`, is outside the 76-entry package map; its current SHA256 is `83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863`.

## Independent checks and observed scope

The complete new producer, v2 shared control, v2 worker and v2 controller were read, along with the complete frozen v1 shared control/worker/controller, BF16 typed policy loader and serial learner. Relevant dependency paths were inspected for capture/compaction, canonical training partition, segmented loss, nested QV/norm/MLP/tiled recomputation, adapter loading/export, source readiness and original-unit monitoring. Complete package/source archive binding was checked for every one of the 76 files, including external runtime files; that hash audit does not assert a full independent audit of every line of the external libraries.

The independent targeted CPU invocation was:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_recomputed_serial_inputs_v2 grpo_workstation_lab.tests.test_qat_recomputed_serial_update_v1 grpo_workstation_lab.tests.test_recomputed_serial_execution_v1 -v
```

All **25 tests passed in 1.847 seconds**: five v2 input/producer tests, seven BF16 learner tests and thirteen prior execution control tests. Passing tests did not cover the two integration defects above. No source tests were edited. CPU profiling emitted a `gpuGetDeviceCount` driver-query failure (code 100), while the tests' `torch.cuda.is_initialized()` assertions remained false and no CUDA tensors/kernels were run. No real model weights, services, registry changes or leases were used.

The actual v2 controller dry run was independently run with CUDA hidden:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/orchestration/recomputed_serial_execution_v2.py --manifest grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU3/manifest.json --dry-run
```

It reported `source_control_draft_only`, `inputs_bound=false`, the exact control digest above, `gpu_admitted=false` and `learner_launched=false`. Actual non-executing `validate` also accepted the frozen draft. This is an expected unbound draft result, not execution readiness.

Independent function-global binding inspection confirmed: v2 worker execution points to v2 control and v2 parent; the actual decorated `measured_calls` object is preserved; v2 launch/executor/monitor functions bind v2 contract; inherited `_validate` resolves v2 episode and prerequisite validators. Thus the one-line snapshot schema correction and GEMMATILEDKERNEL2 prerequisite rerouting are actually reached rather than merely present in unused source.

### Numerical, loading and state contracts inspected

- The typed factory uses frozen original QAT base geometry, nested norm/QV/MLP/tiled attention, BF16 rank-32 adapters and tied embedding/head. The six-rank loader checks world size and source identity, casts actual decompressed source tensors to BF16 before DTensor distribution, retains frozen base parameters and strictly restores required tensors/buffers. No real base load or six-rank FSDP load was attempted.
- The signed K6 segmented loss divides by each rollout's action count; the serialized schedule has one real owner and five zero-advantage short pads per round. The factor of six cancels FSDP rank averaging. Activation storage and graph lifetime are scoped to each actual segment backward call. CPU tests exercise actual synthetic BF16 gradients and graph lifetime, but cannot establish six-rank reduction or long-sequence behavior.
- Zero reward variance is rejected/skipped before loading the model. Numerical parity remains a pre-backward gate for every actual segment. Finite, nonmissing/nonzero gradients, collective norm/clipping, adapter-only AdamW, frozen-base sentinels, changed raw BF16 adapter hash and reload checks remain present.
- Resume binds contract/base/source/adapter identities, preparation deduplication, rank state hashes, optimizer/RNG state and learning rate. CPU tests compare a continuous second update with a restored update; their six state files come from a CPU fixture, not six distinct FSDP ranks. GPU distributed optimizer/RNG resume remains unqualified. The consumer export mismatch above is separate from those existing resume checks.
- The actual runner records snapshot HEAD without archive SHA. The v2 reader independently hashes the archive and requires the same digest in proof and source hashes before deriving a comparison-only field in memory; raw file hashes and HEAD checks remain enforced, and a conflicting optional runner archive hash is rejected.

## Frozen resource and execution controls

The following values describe the reviewed source contract. No live resource admission or systemd configuration was certified:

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
    "artifact_root": "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU3",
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
  }
}
```

The parent controller creates source/readiness admissions only after locked resource/conflict handling and support monitor readiness. The reviewed ownership path binds original runtime PID/start ticks/InvocationID/cgroup, archived/live sources and requested GPU UUID/PID ownership; fail paths stop the exact owner and preserve failed attempts. Main/support resource partitioning is 16 CPU/160 GiB plus 1 CPU/1 GiB, with no swap; main runtime is 7,200 seconds plus a 90-second stop bound. Monitoring checks progress, host/disk/GPU reserves and cleanup receipts. These are inspected guard requirements, not evidence that a real original unit or cleanup has satisfied them.

The exact frozen commands are:

```json
{
  "command": [
    "/usr/bin/env",
    "QAT_LAB_GPU_LEASE=1",
    "CUDA_DEVICE_ORDER=PCI_BUS_ID",
    "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5",
    "OMP_NUM_THREADS=2",
    "MKL_NUM_THREADS=2",
    "PYTHONDONTWRITEBYTECODE=1",
    "/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/recomputed_serial_execution_v2.py",
    "--manifest",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU3/manifest.json",
    "--executor"
  ],
  "learner_command": [
    "/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/torchrun",
    "--nnodes=1",
    "--nproc-per-node=6",
    "--max-restarts=0",
    "--master-addr=127.0.0.1",
    "--master-port=29676",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v2.py",
    "--manifest",
    "/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RECOMPUTEDSERIALGPU3/manifest.json"
  ]
}
```

## Expected unbound gaps and residual qualification gates

The exact candidate remains `draft_missing_real_inputs_and_review`, with `inputs_bound=false`, `prerequisites=null` and `independent_review=null`. Missing genuine preparation and runtime evidence are explicit expected draft gaps; the two findings above are independent correctness defects.

Before any future execution review, use a newly frozen source package that repairs both findings, obtain six original genuine completed captures with distinct seeds/directories and no retries, bind canonical training task number/partition, binary verifier/image identity, original archive SHA/HEAD and explicit raw neutral actor capture, and preserve every source hash. Synthetic fixtures in this review do not satisfy any of those requirements.

Remaining runtime gates include completed source-bound GEMMATILEDKERNEL2 actual efficient forward/recompute/backward receipts on both physical architecture/dimension cases; actual loaded BF16 natural/raw-score policy parity against the original captures and exact zero adapters; actual six-rank source/base/tensor load and resource evidence; independent actual target-length 32k backward qualification before an optimizer attempt; fresh original-unit resource admission/readiness; measured cleanup; and actual adapter export/reload/resume/evaluation qualification. A prelaunch kernel source report alone supplies none of the terminal CUDA evidence required by this learner package. This source review gives no model, policy, training, optimizer, resume, FSDP, GPU or target-length qualification.

## Complete frozen package source map

`Learner` marks the exact 56-entry frozen numerical subset; every row is bound in both live source and the candidate source archive.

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
| `grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py` | `53d75ca71a43a05e4589f6d2e44d9d5d51e6f746cc8dc57641b22dcb02fb443d` | yes |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v1.py` | `1e1e8b7510368907bbe44b4ce620a7d596fa89f15b897a1e3aa7a1af35161d46` |  |
| `grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v2.py` | `5cbeb1846f12d196cac66fd29d0fb5f83319d17996e0d4cfac74ae2717df4c50` |  |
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
| `grpo_workstation_lab/orchestration/reconcile.py` | `e70cb6d7c131005b8f65972d836cae0ed61bc62a2557f70a6d8691604fac1247` |  |
| `grpo_workstation_lab/orchestration/sample_resource.py` | `c69d7f13119f56cfdbd98ddab874e0edb041c99b33df9ee7a233982a267e2a39` | yes |
| `grpo_workstation_lab/reports/qat_chunked_replay_binding_v1_cpu_candidate.json` | `086426f073538e4d2c73f9f61113ca66d1efb5c2e22216876f111922c7c47020` | yes |
| `grpo_workstation_lab/reports/qat_recomputed_serial_update_v1_cpu_candidate.json` | `a08a6de0fe4232b38a4a8b4d233109dad6cc46845568cae2bec6b6e2d8d69ac0` |  |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v2.py` | `72813ec4ed536a4d31fe7906852cdf56dbcd7e5d36158f8c3b2ffaa53b9cd2b2` |  |
| `grpo_workstation_lab/tests/test_natural17_chunked_replay_v1.py` | `89602e237bcb1be311359abae66a5125d1a996e9d61ce77a8f90b95e3d472d1c` | yes |
| `grpo_workstation_lab/tests/test_natural17_recomputed_replay_v1.py` | `f4d44a327842156f782da973a9561077ff638332ced1df5be4e7fec707a2a282` | yes |
| `grpo_workstation_lab/tests/test_qat_chunked_replay_binding_v1.py` | `3b2e4a6d2828d6d7e61ffbb74e7f80bf1109e5a710aa85959d25c70dfcf11fa2` | yes |
| `grpo_workstation_lab/tests/test_qat_loss_entry_cpu_integration_v1.py` | `8b5d90116761962eff6effc51a3ae19c9359c746770620289e9aa2f5d71f6ae1` | yes |
| `grpo_workstation_lab/tests/test_qat_recomputed_mlp_policy_v1.py` | `77c55d40f48e7c2a4d2d7f88d53345c4e8ef6da034d3869b980e852fedecdc73` | yes |
| `grpo_workstation_lab/tests/test_qat_recomputed_qv_norm_policy_v1.py` | `75cbfeeb32831618efc6e35edc1769f556e5387ce916471d3b17a9cfbb99903e` | yes |
| `grpo_workstation_lab/tests/test_qat_recomputed_serial_update_v1.py` | `d58e973f41d8ac17da5e08698c4326d32324e1b61dc52ab226fd5053d6af17be` | yes |
| `grpo_workstation_lab/tests/test_qat_tiled_policy_v1.py` | `c680bb174347f7ce5098f7efc04cf714fa417a0c8d06ec646decbe55c8dbdfd6` | yes |
| `grpo_workstation_lab/tests/test_recomputed_serial_execution_v1.py` | `c32f05b3c42f11a6e18572bf9091e12eb488b2259203b5bf790de860d590e545` |  |
| `grpo_workstation_lab/tests/test_recomputed_serial_inputs_v2.py` | `03f85d4b4eebdb2d5d62fa42012fbdde33a6c5d04763c9ca568d7ad4c6bd306c` |  |
| `models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja` | `94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413` | yes |
| `models/gemma-4-31b-it-qat-w4a16-ct/config.json` | `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2` | yes |
| `models/gemma-4-31b-it-qat-w4a16-ct/tokenizer_config.json` | `a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200` | yes |

This report was created exclusively as a new artifact. No preexisting review was overwritten.
