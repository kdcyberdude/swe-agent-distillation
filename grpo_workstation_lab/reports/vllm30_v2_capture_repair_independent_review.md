# vLLM V2 request-ID repair: independent CPU rereview

**Verdict:** PASS the repaired internal/native/external ID join and no V1 fixture regression. **FAIL isolated natural-call admission:** the unchanged V2 tap rejects the installed vLLM 0.30 default `ubatch_size=0` even though that means microbatching is off. No GPU, Docker, service, package, or implementation code was changed in this review.

## Reproduction and exact bytes

| Artifact | SHA256 |
| --- | --- |
| repaired `adapters/vllm30_v2_capture_tap_v1.py` | `2f6ac3834a90561a89cd409276869c0235d3a1766df9283a040d7f45e24fba38` |
| repaired `tests/test_vllm30_v2_capture_tap_v1.py` | `8f50e6d899b9d1417f40e8d12ff37079cff0373cbdbde55f4532003307be177f` |
| unchanged `adapters/vllm30_v2_capture_patch_v1.py` | `f12b7924e3789ef7390ac83e1d39f04e0eda7857e9cc1902292afcab4ad71a30` |
| staged V2 worker / native output processor | `8f5e60cdf1345932a8ec51f7288b6ae8a049f8e71fe9805375deedad8b1a950f` / `da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81` |
| unchanged V1 terminal / HTTP binding | `e3697eece282ed8a27b8b4f10de703043b494a5f20869c48631110f1347e73f0` / `c618f4b02161ba1c5014b3c06cd0b50cf94e3afa5c024ee74a7a1474470c993d` |
| installed `vllm/config/parallel.py` | `f012ace89e3fb730a467f729f602679bc145c49f0d10721811c9d818570e7b2b` |

`timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_capture_tap_v1.py -v` returned **15 tests OK**. The same command with `-p test_vllm30_capture_tap_v1.py` returned **6 tests OK**. These use installed V2 `SamplingParams`, `SamplerOutput` and `LogprobsTensors`, but a fake `AsyncOutput` and request state. The pinned staged sources still render; they were not activated in a live process.

## Repaired ID join passes its CPU contract

Installed `AsyncLLM.add_request` calls `InputProcessor.assign_request_id`, which normally appends a random suffix to the external ID (`vllm/v1/engine/input_processor.py:261-279`). The repaired V2 `bind_captured_completion` requires each original worker step's `native_request_id` **and** `request_id` to match `terminal.native_request_id`, checks cumulative worker/native IDs, then copies steps with `request_id=terminal.request_id` for the existing HTTP validator (`vllm30_v2_capture_tap_v1.py:114-141`). Original worker receipts remain unchanged. The inherited validator requires HTTP response ID to equal that external ID and checks ordered positions, selected token IDs, selected raw scores, controls, and finish reason (`live_sampler_binding_v1.py:54-107`). Returned evidence names both IDs. Tests cover random-suffix and unrelated opaque internal IDs, wrong worker/native/HTTP IDs, mixed worker IDs, duplicate positions and registration. This fixes the mismatch reproduced in `reports/vllm30_v2_capture_independent_review.md` without assuming an ID prefix or disabling vLLM randomization.

The installed V2 ordinary source remains compatible in the narrow shape inspected earlier: PP-last sampling at `vllm/v1/worker/gpu/model_runner.py:2016-2120`; `AsyncOutput` has CPU copies of sampled IDs, counts and logprob tensors; `compute_topk_scores` places the sampled token and its raw log softmax in first column. The repaired join does not change selected-score or sampling-density calculation. The saved tests still do not exercise actual CUDA copy ordering, final stop token, or HTTP/native execution.

## Newly identified blocking default-path mismatch

The tap rejects `runner.vllm_config.parallel_config.ubatch_size != 1` at `vllm30_v2_capture_tap_v1.py:51-60`. Installed `ParallelConfig` declares `ubatch_size=0` by default and `enable_dbo=False` (`vllm/config/parallel.py:222-225`); its `use_ubatching` property is true only if DBO is enabled or `ubatch_size > 1` (lines 595-601). CPU instantiation of `ParallelConfig()` printed `default_ubatch 0` and `default_enable_dbo False`. The archived PP3 server's `experiments/APV3SERVE0/server_config_frozen.json` does not pass an ubatch override. The V2 test fixture sets `ubatch_size=1` (`test_vllm30_v2_capture_tap_v1.py:30-34`), concealing the installed default.

Independent CPU reproduction from project root:

```text
benchmarks/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, 'grpo_workstation_lab/tests')
from test_vllm30_v2_capture_tap_v1 import fixture, capture_postprocess
runner, batch, copied = fixture()
runner.vllm_config.parallel_config.ubatch_size = 0
try:
    capture_postprocess(runner, batch, copied, None)
except ValueError as exc:
    print(f'{type(exc).__name__}: {exc}')
else:
    raise AssertionError('unexpected capture success')
PY
# ValueError: ordinary V2 sampler path required
```

**Repair direction for the author:** reject actual microbatching via the installed `parallel_config.use_ubatching` predicate, or explicitly admit `ubatch_size` 0/1 while still rejecting DBO and >1. Add default-0, explicit-1 and >1 CPU cases against installed `ParallelConfig`; independently review the exact new bytes before launch. I did not edit the tap.

## Remaining live gates

The request registration dictionary still has no terminal cleanup (`vllm30_v2_capture_tap_v1.py:17-44`), so long-lived K=6 collection risks retained metadata and reused/resumed IDs fail. The join checks IDs but does not bind worker receipt PID to a live PP-last worker itself; the parent collector must attest PID/cgroup/UUID and complete receipt coverage. The staged files are not shown to be imported by all PP workers/API in an isolated service; no resident QAT weight or adapter identity witness, natural final-token/score join, overhead measurement, compactor-call capture, or 32,768-input plus 32,768-output call exists. The #5 K=6 group and real optimizer remain closed. Binary verifier 1/0 within K=6 and zero-variance no-update are separate required gates; this tap does not alter them.
