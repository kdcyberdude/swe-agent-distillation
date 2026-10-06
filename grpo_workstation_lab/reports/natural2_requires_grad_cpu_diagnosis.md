# NATURAL2 `requires_grad` resident-guard failure: CPU diagnosis

Status: source-backed diagnosis and bounded repair proposal only. No NATURAL2 source, launch control, GPU job, Docker environment, or systemd unit was changed by this investigation.

## Observed failure

The three private NATURAL2 guard-failure receipts (`experiments/VLLM30V2NATURAL2/resident/guard-failure-pp{0,1,2}-*.json`) share invocation `0f8a3123814f4c5e8de40306a90895f5` and report `selected base tensor is trainable` for `model.language_model.layers.{0,20,40}.input_layernorm.weight`, respectively. All identify the expected `Gemma4ForConditionalGeneration` → `Gemma4ForCausalLM` → `Gemma4Model` class chain and `CompressedTensorsConfig` class. The exact runtime `quant_config.get_name()` result is **not** in the failure receipts. The unit log has the same three stack traces at `vllm30_v2_resident_identity_v2.py:189`.

No `resident-*.json` receipt exists. The guard stops at the first `requires_grad` check, so NATURAL2 did **not** reach the second selected layer norm, `weight_shape` byte comparisons, packed/scale layout checks, promotion, or a request. Expected classes passed; selected checkpoint bytes and Marlin layout remain unverified for NATURAL2.

## Why the guard rejects a normal serving parameter

Installed vLLM 0.30 `gemma4.py:632-640` constructs `input_layernorm` and `post_attention_layernorm` as `RMSNorm`. Its `layers/layernorm.py:55-66` wraps the weight in `nn.Parameter(self.weight)` without `requires_grad=False`. PyTorch `nn.Parameter` defaults to `requires_grad=True`. The same installed `model_loader/base_loader.py:56-93` loads the weights and returns `model.eval()`; eval mode does not turn off a parameter's `requires_grad` flag. The staged worker's `GPUModelRunner.execute_model` is decorated with `@torch.inference_mode()` (`vllm30_v2_capture_staged_v3/.../model_runner.py:1630-1641`). A bounded CPU check with the project's torch `2.13.0+cu130` returned `True` for a new parameter, `True` after `.eval()`, and an inference output with `requires_grad=False` and `weight.grad=None`.

Thus the flag is autograd eligibility metadata, **not evidence that serving created an optimizer, took a gradient step, or changed a base tensor**. It is also not evidence that the future learner's base is frozen. The learner must separately prove frozen base parameters and unchanged base bytes across actual GRPO updates. The serving witness should report norm flags while enforcing resident checkpoint bytes and zero-adapter request identity.

Source SHA-256 pins for this inference:

| Source | SHA-256 |
|---|---|
| installed `vllm/model_executor/models/gemma4.py` | `16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3` |
| installed `vllm/model_executor/layers/layernorm.py` | `4126258bf85aa3af54c78cfbf2a0f32000491e42be37661f2d1ac9f0beea00f3` |
| installed `vllm/model_executor/model_loader/base_loader.py` | `5291c330c4ed5634a9ea1d535364c26162b60251aa2af03fd409b88c34d836e2` |
| installed `vllm/model_executor/parameter.py` | `ff6054fbd19ec932c548d562c6f4cc4506383b71cbe411fcfd554c8b1d87b510` |
| installed `vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py` | `2a96b958000f6340756f9003d9fa5a7f743c71b76558f7e153dcbad4ab077240` |
| staged V3 worker `adapters/vllm30_v2_capture_staged_v3/vllm/v1/worker/gpu/model_runner.py` | `48fd38cd2b1328bd1fd196f1db4c36bd8434886e768d6428e755f1086bc2196c` |
| current guard `adapters/vllm30_v2_resident_identity_v2.py` | `1a8561873e87b72bdcfe42f840c893df85ce63a0b44852a2c797d553d1c8926f` |

The quant scheme constructs `weight_packed`, `weight_scale`, and `weight_shape` as subclasses of `BasevLLMParameter`; its `parameter.py:39-40` explicitly sets `requires_grad=False`. The current guard only checks the packed and scale flags. A versioned repair should **retain** those two false-flag checks, record the three selected tensor flags (including `weight_shape`), and also require `weight_shape.requires_grad is False`. This preserves an indicator of the compressed representation without imposing learner freeze semantics on serving layer norms. A flag mismatch in packed/scale/shape, or class/quant/Marlin mismatch, remains a hard failure.

## Narrow repair proposal for independent review

Use a **fresh experiment ID** and new source-pinned helper/hook/staged overlay/launcher/control files; leave NATURAL2 bytes immutable. In the resident helper, replace only the unconditional selected-tensor `requires_grad` rejection with receipt fields carrying each tensor's actual boolean flag. For the two RMSNorm weights, require the source-backed `True` value if exact type provenance and strict expected metadata remain in force; for `weight_shape`, require `False`. Check selected source/resident byte equality as before. Continue to require exact top/inner/text model classes, `CompressedTensorsConfig.get_name()=="compressed-tensors"`, WNA16 scheme, Marlin kernel, packed/scale dtype and shape, packed/scale `requires_grad=False`, no loaded adapter, rank-32 capacity, and the existing full-checkpoint preflight identity. Do not silently call these three fingerprints full checkpoint equivalence.

For serving base immutability, record the three selected tensor bytes and bounded deterministic packed/scale byte samples at load, then re-read the **same live PP model tensors** after the one native request finishes on every rank. A minimal staged hook can use `finish_requests(scheduler_output)` after checking the exact native request ID in `finished_req_ids`, before removing request state; each PP worker writes a private create-only post-request receipt tied to its prior resident/request receipts and PID/boot/invocation. The post attestor must require all three post receipts and equal before/after selected hashes, shapes, flags, and zero loaded adapter. If the vLLM scheduler does not send a finish notification to every PP rank, this proposal must fail closed and be revised from observed evidence; do not infer immutability from the frontend HTTP response alone. Bounded sampling of packed/scale bytes is partial evidence only. The learner's frozen-base gate remains a separate actual-update byte/optimizer/gradient test.

CPU fixtures should cover `RMSNorm` weights with `requires_grad=True` and correct bytes (pass), mutated norm bytes (fail), packed/scale/shape flag drift (fail), incorrect quant/Marlin classes (fail), and missing/foreign post-request PP receipts (fail). Recheck source SHA closure, 0600/0700 receipt modes, exact private root, and deterministic cleanup before independent review.

## Stop rule

Do not reuse NATURAL2 or launch another GPU retry on this report alone. After the independent evaluator approves a complete fresh-ID versioned patch and current lease/health reconciliation, permit at most **one** bounded retry under the existing 900-second server cap, 300-second all-PP resident cutoff, 500-second actor admission/start deadline, 360-second actor cap, zero swap, 2 GiB selected-GPU free reserve, and one archived task-#5 diagnostic token. Stop the owned service on any selected byte/quant mismatch, missing rank, guard failure, absent post-request receipt, OOM, swap, foreign selected GPU process, or deadline failure. Record the exact failure and re-evaluate before any further load.
