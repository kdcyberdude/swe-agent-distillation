# V2 resident witness hooks and isolated launcher: CPU result

**2026-09-29 verdict:** New, source-pinned staged files, opt-in overlay, and unlaunched service command are CPU-ready for independent review. Seven hook tests, four overlay tests, four launcher tests, and the ten earlier identity-helper tests pass. No GPU, Docker, vLLM service, installed package, existing staged V1 file, checkpoint, shared lab config, or system service was changed. There is no live resident or natural-call result.

## Exact implementation

| Artifact | SHA256 |
| --- | --- |
| `adapters/vllm30_v2_resident_identity_v1.py` (unchanged helper) | `880580554b73bf50ab9a97cc4035f309b667e65588d22452efe40960becb8114` |
| `adapters/vllm30_v2_resident_hook_v2.py` | `f307363e0bb4e8898f5bbf6a30e8a93fe1a0f35d0d53b3865a1098514c4e5164` |
| `adapters/vllm30_v2_resident_patch_v2.py` | `1af37a64623c90a0e04c336de7c2f6ccaca576cc0894616f381744f7892497d7` |
| `adapters/vllm30_v2_capture_staged_v2/vllm/v1/worker/gpu/model_runner.py` | `6e18ede854b74236c02b1fff3c829f9a80e2b4b5fd566fc95a60b6ab67db4377` |
| `adapters/vllm30_v2_capture_staged_v2/vllm/v1/engine/output_processor.py` | `da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81` |
| `adapters/vllm30_v2_activation_v2.py` | `6d7fcb6fa3d61697d0f80c5fc7ebf9c240d466a3f9f70c9a446a1fe76dc99e25` |
| `adapters/vllm30_v2_activation_site_v2/sitecustomize.py` | `f11396ccaa79257e5e1cca5bc28e79552cc26642e4f3aef50be18f0db63aebd4` |
| `adapters/vllm30_v2_resident_launcher_v2.py` | `52e1a863383da7586805c2f32196528e565e8be7338006cbba1b93a9eed2f542` |

The renderer reads the exact immutable V1 staged worker SHA `8f5e60cdf1345932a8ec51f7288b6ae8a049f8e71fe9805375deedad8b1a950f` and terminal SHA `da707e...`, checks one occurrence of each insertion anchor, and compiles the new output. The terminal's bytes are unchanged. The V2 worker inserts `after_model_load(self)` immediately after `load_lora_model` in `GPUModelRunner.load_model`, while the model remains inside `DeviceMemoryProfiler` and before `init_model_state`. It inserts `before_request(self, new_req_data, req_id)` in `add_requests` immediately after `req_id = new_req_data.req_id`, before `_remove_request`, `req_states.add_request`, and `lora_state.add_request`. These insertion positions apply to **every PP worker**, unlike the existing last-PP sampler capture hook.

`after_model_load` checks the private absolute `GRPO_LAB_V2_RESIDENT_DIR`, obtains the installed PP rank, calls the existing exact selected-resident QAT helper, and writes one create-only fsynced `resident-pp<rank>-<pid>.json`. That helper compares two 10,752-byte resident BF16 norms and the 16-byte projection shape tensor with exact slices of the local safetensors file, checks 4-bit/group-32 symmetric WNA16/Marlin structure, rank-32 serving capacity, and no loaded LoRA. This is selected-byte proof, **not** a full model scan/equivalence proof.

`before_request` requires the resident record in the same PID/PP rank/activation boot ID/systemd invocation, rejects a nonzero LoRA request or a newly loaded adapter, validates the opaque native request ID and prompt token IDs, and writes one create-only fsynced per-rank request receipt. The request receipt contains native request ID, prompt count/digest, policy version `base`, and SHA256 of the exact durable resident receipt. It deliberately does not persist prompt token contents here; the sampler/actor capture contract must do that. Duplicate native IDs fail rather than silently regenerate a selective request. It rejects a resumed streaming update with the same ID pending a separately reviewed continuation design.

The new `sitecustomize` is inert unless `GRPO_LAB_V2_RESIDENT_ENABLE=1`. With opt-in it checks vLLM 0.30.0, the exact benchmarks virtual environment, original installed and staged worker/terminal hashes, the three lab helper hashes, and owner-only mode-0700 import/capture/resident directories. It compiles the exact staged bytes rather than loading a `.pyc` and writes per-process activation/import receipts including PID, boot ID, and `INVOCATION_ID`. Any opted-in activation or targeted import failure exits 86. The launcher pins all source files, emits only a read-only plan under `--dry-run`, and requires the parent-owned `grpo-lab-vllm30v2resident0.service` cgroup and invocation before `--execute`; it reserves no resources itself. It uses new artifact root `experiments/VLLM30V2RESIDENT0`, loopback port 8023, and physical GPUs 0/1/5 as a **proposed exclusive allocation**. All server flags otherwise match archived APV3SERVE0; no service was started.

## Executed checks

```text
timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_resident_hook_v2.py -v
# 7 tests OK
timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_activation_v2.py -v
# 4 tests OK; fresh CPU subprocess imports staged worker/terminal under opt-in
timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_resident_launcher_v2.py -v
# 4 tests OK; dry-run is read-only and --execute without the owned lease fails
timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_resident_identity_v1.py -v
# 10 tests OK
timeout 120s python3 grpo_workstation_lab/adapters/vllm30_v2_resident_launcher_v2.py --dry-run
# exit 0; exact unlaunched command, environment, source pins, and recorded model SHA printed
```

The hook fixture checks PID/boot/invocation/request-ID linkage and SHA of the durable resident file; bad adapter, repeated ID, wrong process identity, malformed prompt, and repeated load fail. The renderer test checks the hook executes before request state mutation. Overlay tests verify exact module `__file__` and SHA in a fresh CPU subprocess, inert non-opted imports, and fail-closed missing directory/bad opt-in. These fixtures do **not** execute vLLM's actual CUDA load or real `NewRequestData` across three PP ranks.

## Admission and remaining evidence

Independent reviewer should inspect the new staged/overlay/launcher bytes and the inherited V2 capture tap before the parent freezes a bounded control plan. The parent must reconcile all GPU leases, Docker and port state, preserve GPU6/unrelated jobs, prehash the full 23-GB checkpoint **once** per immutable launch and match dev/inode/size/mtime to the three worker receipts, bind all activation/resident/request receipts to the three live PP worker PIDs/cgroup/GPU UUIDs, and join request IDs and selected scores to the native terminal plus HTTP response. The launcher only records the pre-existing full SHA; it does not recompute it. The companion first-call actor remains a separate parent-owned artifact.

The base-policy zero-adapter arm is all this hook admits. Nonzero adapter rank-32 loaded tensors/policy-version sync require another witness. Live request chronology, compactor calls, K=6 group, binary rewards, optimizer/update/resume/evaluation, numerical serving/learner parity, and the 32,768-input plus 32,768-output case remain unverified. A successful service startup or CPU import is not a real result.
