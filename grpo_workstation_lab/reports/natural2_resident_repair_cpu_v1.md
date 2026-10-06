# NATURAL2: conditional-wrapper resident repair and bounded same-service probe

Status: CPU-prepared and tested; **no NATURAL2 GPU, Docker, or systemd job was launched by this implementation agent**. The independent evaluator must review the exact-byte controls before the parent starts the single bounded job.

## Evidence and controlled change

NATURAL1 loaded the checkpoint through vLLM but all three PP ranks failed the old resident class guard before creating resident receipts. Its unit log named `Gemma4ForConditionalGeneration` at the LoRA manager. Installed vLLM 0.30 `gemma4_mm.py` (SHA-256 `ee77a4f9884524e35219e8230a65f73eef675f2a23540cb267a25bf7029ea9b7`) defines that top wrapper and constructs `.language_model: Gemma4ForCausalLM`; `gemma4.py` defines the latter's `.model: Gemma4Model`. See [NATURAL1 diagnosis](natural1_resident_class_cpu_diagnosis.md). This is source-backed; the exact failed NATURAL1 conjunct was not emitted at runtime.

NATURAL2 checks each class separately, then uses `top.language_model.model.layers` and maps selected checkpoint names `model.language_model.layers.*` to resident names `language_model.model.layers.*`. It retains exact `CompressedTensorsConfig`/`compressed-tensors`, WNA16 Marlin, packed tensor dtype/shape, selected byte comparisons from the existing checkpoint, no loaded adapter, base policy version, and rank-32 serving capacity. A class/quant/byte failure writes a private, create-only, per-PP guard-failure receipt before reraising. Three selected fingerprints are **partial resident evidence**, never full resident equivalence. The full 23 GB checkpoint hash was previously recorded; this retry checks inode, size, and mtime against that preflight without rehashing all weights.

The staged worker V3 differs from staged V2 only at two hook imports. No installed vLLM file or frozen NATURAL0/1 file was edited. The short private `/tmp/grpo-v2n2-u1000` is explicit as both `TMPDIR` and `VLLM_RPC_BASE_PATH`; dry-run computes an 85-byte maximum ZeroMQ socket path, below the 107-byte bound. The launcher plans PP3 on physical GPUs 0/1/5, 65,536 total context, 32,768 input and 32,768 output ceilings, zero loaded adapter with LoRA rank-32 capacity, and one diagnostic generation token. These are **configured limits**, not qualification of the 32K+32K case.

## Autonomous control branch

The monitor owns the create-only `pre_request_attestation.json` and `resident_promotion.json`. The parent must **not** run the pre-attestor or promotion writer concurrently. The monitor retries the source-pinned pre-attestor only after exactly three resident receipts appear; it creates promotion only when all three live PP rank/UUID/PID/start identities, receipt hashes, zero adapter, unit invocation, listener, and selected checkpoint evidence match at service elapsed time no later than 300 seconds. Any guard-failure receipt or missing promotion at 300 seconds stops only the exact bound service.

After promotion, the parent reads and independently verifies the saved receipts and runs the fresh actor admission command in `live_gates_plan.json`. Admission checks the current listener, alias, all PP identities, selected GPU ownership/free reserve, cgroup swap/OOM, and host pressure. It must complete by service elapsed 500 seconds. Only then may the parent execute the **one** actor command frozen in `actor_control_plan.json`. The actor process itself checks the exact live server invocation/PID/start and its own unit/cgroup with server elapsed time no later than 500 seconds **before its first HTTP request**, then emits create-only `actor_start.json`. Monitor stops the owned service if admission is absent after 500 seconds, actor start is absent 30 seconds after admission or at 500 seconds, or the actor unit terminates without `natural_join.json`. Actor systemd cap is 360 seconds, monitor cap 895 seconds, server cap 900 seconds, leaving at least 35 seconds for cleanup when actor starts by 500 seconds. Parent exact-stops after joined post-attestation; the 900-second unit cap remains the independent backstop.

This remains a one-token diagnostic from archived task **#5 (`fastapi_14301`)**, with no retry, update, or GRPO group. It cannot establish training correctness, compaction, nonzero LoRA parity, or target-length feasibility.

## Frozen files and digests

| File (under `grpo_workstation_lab/`) | SHA-256 |
|---|---|
| `adapters/vllm30_v2_resident_identity_v2.py` | `1a8561873e87b72bdcfe42f840c893df85ce63a0b44852a2c797d553d1c8926f` |
| `adapters/vllm30_v2_resident_hook_v3.py` | `fecd2f9ce540b53756b46541c1445924b6cbf99262aa648cdb48949b7afb90b5` |
| `adapters/vllm30_v2_capture_staged_v3/vllm/v1/worker/gpu/model_runner.py` | `48fd38cd2b1328bd1fd196f1db4c36bd8434886e768d6428e755f1086bc2196c` |
| `adapters/vllm30_v2_activation_v3.py` | `4ed9e3006eee9727d0843869c186c5451ef2aa9daa339ee4d5dffff63541c682` |
| `adapters/vllm30_v2_natural2_resident_launcher_v1.py` | `262534c4a9dbc4c43df626427af82144f7d5e839a06cd5b41e152c3d24372f64` |
| `adapters/vllm30_v2_natural2_live_witness_v1.py` | `6c371999860844e12528e725fb7ccae5788a2f38088c8e669f836b2de1aea0ee` |
| `adapters/vllm30_v2_natural2_actor_admission_v1.py` | `53af41d7b1635a2cd64e732a070a7fb1903a8a833dd8ecc4213e3ccff4832a8b` |
| `adapters/vllm30_v2_natural2_actor_v1.py` | `e1412d7828065a50ea1214b30e6b389bfc6666925fb61842d7d004e914918466` |
| `orchestration/vllm30_v2_natural2_promotion_v1.py` | `6abc6cad0f4dba1509165091dbfa212f2c6e20621f884daef91f3098b6713c96` |
| `orchestration/vllm30_v2_natural2_monitor_v1.py` | `252244067acd8a0668148eb3b89f9a5694deb97b464dc80f6c0837d364e4a369` |
| `experiments/VLLM30V2NATURAL2/actor_control_plan.json` | `556fa42f6b27c39125007edf69f04d3d9b1e07601e5671bf7b6e5ea67349377f` |
| `experiments/VLLM30V2NATURAL2/live_gates_plan.json` | `45ed7a85863534dab2578b228ababfbbaa8e4be6a5b9baf9bdba2383e7d07733` |
| `experiments/VLLM30V2NATURAL2/external_controls_plan.json` | `3c464b7f346faefc799c13dd04f32ff9bb668240aa4f1c0242ffc6ea6c423212` |
| `experiments/VLLM30V2NATURAL2/manifest.json` | `166219cd53af9fd07df739aa1d7cef28f746d388c8567aa9e23c3f8fb208600f` |

Other pinned paths and hashes, including the activation site, staged output processor, patch renderer, local model files, and full-hash preflight, are in the launcher's `source_sha256` map. The manifest and plans are private 0600 files under the private 0700 experiment root.

## CPU checks and exact parent commands

From `/home/kd/Desktop/proj/gemma_swe`:

```sh
python3 -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_resident_identity_v2.py grpo_workstation_lab/tests/test_vllm30_v2_resident_hook_v3.py grpo_workstation_lab/tests/test_vllm30_v2_natural2_promotion_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural2_contract_v1.py
/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural2_resident_launcher_v1.py --dry-run
```

Observed: **30 passed in 1.02 s** and source-pinned dry-run completed; no service launched. CPU fixtures reject wrong top/inner/text model, wrong quantization, selected byte drift, rank/UUID/PID drift, guard failure, missed 300-second promotion, foreign actor start, missed actor-start grace, and actor terminal without join.

After independent review and fresh live resource/lease reconciliation, the parent runs the exact `lease_command` then the exact `telemetry_command` and `monitor_command` arrays from `experiments/VLLM30V2NATURAL2/external_controls_plan.json`. The lease invokes the manifest's `gpu_command`. The monitor creates pre-attestation and promotion. When `resident_promotion.json` is present and independently verified, the parent runs the exact `actor_admission_command` from `live_gates_plan.json`, then the exact `argv` from `actor_control_plan.json`. The parent runs `post_command` from `live_gates_plan.json` after a successful join, then exact-stops the owned actor/server/monitor/telemetry units and reconciles processes, leases, and the private temporary directory. Do not launch an actor on any failed gate or reuse the ID after a failed attempt.

No NATURAL2 live evidence exists yet. The next milestone is a real three-rank resident receipt set and one worker/native/HTTP joined token, followed by exact cleanup. A failure is a recorded result and requires a fresh ID for any retry.
