# V2 resident QAT identity witness: CPU implementation

**Scope and verdict, 2026-09-29:** CPU helper and ten tests pass. No GPU, Docker, service, installed package, staged worker, shared config, or checkpoint file was changed. This is **not** a live resident attestation. The helper has not been imported by a PP worker. The current first-call arm is the base policy with no loaded/requested LoRA; a nonzero rank-32 adapter needs a separate resident adapter witness.

## Pinned observations

- The intended checkpoint is `models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors`, 23,265,352,448 bytes. The pre-existing full-file SHA256 record is `inventory/model_safetensors.sha256`: `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`. This CPU work did **not** recompute that digest. The config SHA256 is `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2`.
- The actual local safetensors header is 266,880 bytes and describes 2,009 tensors. On each expected PP3 stage (layers 0, 20, 40), the `input_layernorm.weight` and `post_attention_layernorm.weight` are BF16 `[5376]` (10,752 bytes each); `self_attn.o_proj.weight_shape` is I64 `[2]` (16 bytes) and contains `(5376, 8192)`. The helper reads only those named slices and the header through `pread`, checks file identity before/after, and compares exact bytes with the resident tensors. It writes SHA256 digests, not tensor contents, to the receipt.
- The installed `vllm/model_executor/models/gemma4.py` SHA256 is `16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3`. Its `Gemma4ForCausalLM.load_weights` maps `model.language_model.*` to `model.*` (`:1644-1717`), `Gemma4Model` gets PP layer bounds from `make_layers` (`:1071`), and `get_pp_indices` assigns 20/20/20 layers by default with 60 layers and PP3 (`vllm/distributed/utils.py:127-173`). An explicit `VLLM_PP_LAYER_PARTITION` override would fail this narrow witness and require review.
- The compressed scheme source SHA is `2a96b958000f6340756f9003d9fa5a7f743c71b76558f7e153dcbad4ab077240`; its WNA16 implementation creates packed int32 weights and BF16 group scales and calls the kernel's post-load conversion (`compressed_tensors_wNa16.py:68-166,230-237`). Marlin source SHA is `fef6ff0c4a945809bdc09c2bf684c0dceb7080d40f309fbc0535a94b992dc700`; it **repacks and permutes** those tensors after loading (`marlin.py:60-160`). The archived APV3SERVE0 unit log says all PP ranks selected `MarlinLinearKernel` (`experiments/APV3SERVE0/unit.log:43-47`), but that log is historical and not a witness for a future service.

## New helper and executed CPU checks

`adapters/vllm30_v2_resident_identity_v1.py` validates the exact checkpoint path, config, vLLM source bytes, Gemma4 text-only resident classes, compressed-tensors quant config, 4-bit/group-32 symmetric WNA16 Marlin method, PP3 partition, 65,536 server length, LoRA rank **capacity** 32, no loaded adapter, selected frozen BF16 norms, and selected packed `weight_shape`. It records packed/scale dtype and shape but **does not** assert checkpoint-packed bytes equal post-Marlin bytes. `require_base_request` rejects any request with a LoRA adapter. Receipts are create-only and fsynced.

Executed from project root:

```text
timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_resident_identity_v1.py -v
Ran 10 tests in 0.03s — OK
```

CPU fixtures reproduce selected local bytes on PP ranks 0/1/2; reject a changed resident BF16 value, a wrong partition, wrong quant group size, dummy load, loaded/requested LoRA, missing tensor, source pin drift, and CPU tensors when CUDA is required. A create-only receipt test rejects overwrite. Fixtures are duck-typed CPU objects, not a real loaded vLLM model. The actual `capture_base_resident` call with `require_cuda=True` remains unexecuted.

## Required staged hook and live admission

The helper is deliberately inert until the parent owns a reviewed versioned change to the staged V2 worker. In `vllm/v1/worker/gpu/model_runner.py`, place an opt-in hook **after** the `self.model = self.load_lora_model(...)` branch in `GPUModelRunner.load_model` and before `init_model_state` (installed source around lines 400–445): obtain `get_pp_group().rank_in_group`, call `capture_base_resident(self, pp_rank=rank, vllm_root=<installed vllm package root>)`, and write a create-only receipt under a new absolute lab-owned directory. The hook must be enabled only for the base-policy natural-call service and fail startup on any mismatch. Another opt-in call to `require_base_request(new_req_data)` belongs before `self.lora_state.add_request(...)` in the request registration path (installed source around line 1159), on **all** PP ranks. The current V2 capture hook only observes the last PP rank's sampler registration and does not prove all-rank zero adapter use.

Any new staged worker bytes require a new renderer pin, a new activation overlay pin, CPU tests, independent review, and a fresh launch manifest. The parent's service monitor must bind all three resident receipts to live PP worker PIDs, GPU UUIDs, cgroup/invocation, activated staged-module SHA receipts, and one preflight full-file checkpoint hash with matching inode/size/mtime. The helper repeats the cheap file identity and selected-slice checks but intentionally avoids three full 23-GB scans. The helper's `recorded_full_sha256` field is **not** a live full-hash verification. The parent must separately verify the full hash once per immutable launch and keep that cost in setup accounting.

**Remaining gates:** a live PP3 selected-resident receipt; full source hash bound to this launch; per-request zero adapter on every worker; current V2 sampler and native/HTTP token join; nonzero adapter rank/weights and policy-version sync after update; full resident effective-weight equivalence; the K=6 task group, optimizer/resume/evaluation; and the combined 32,768-input plus 32,768-output call. Selected fingerprints cannot establish whole-model equality or numerical serving/learner parity.
