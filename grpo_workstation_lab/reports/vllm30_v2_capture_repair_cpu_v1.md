# vLLM 0.30 V2 capture: internal/external request ID join repair

**Scope:** CPU-only repair of the independently reproduced join failure in
`reports/vllm30_v2_capture_independent_review.md`. No GPU, Docker, service,
installed package, staged worker source, or old V1 hook was changed.

## Exact inputs and result

| File | SHA256 after repair |
| --- | --- |
| `adapters/vllm30_v2_capture_tap_v1.py` | `2f6ac3834a90561a89cd409276869c0235d3a1766df9283a040d7f45e24fba38` |
| `tests/test_vllm30_v2_capture_tap_v1.py` | `8f50e6d899b9d1417f40e8d12ff37079cff0373cbdbde55f4532003307be177f` |
| unchanged `adapters/vllm30_v2_capture_patch_v1.py` | `f12b7924e3789ef7390ac83e1d39f04e0eda7857e9cc1902292afcab4ad71a30` |
| unchanged V1 terminal source | `e3697eece282ed8a27b8b4f10de703043b494a5f20869c48631110f1347e73f0` |
| unchanged HTTP validator | `c618f4b02161ba1c5014b3c06cd0b50cf94e3afa5c024ee74a7a1474470c993d` |

`timeout 120s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_capture_tap_v1.py -v` exited 0: **15 tests passed**. This includes the installed-source pinned render/compile test, a normal randomized internal ID distinct from the external chat ID, an opaque internal ID with no shared prefix, original worker-receipt preservation, mismatched internal/native/HTTP IDs, mixed worker IDs, duplicate positions, duplicate register/worker receipt, and the prior sampler row checks.

The V2 `bind_captured_completion` now requires every original worker step's `native_request_id` **and** `request_id` to equal the native terminal's internal ID. It compares worker and terminal cumulative token IDs, then copies the worker steps with only `request_id` set to the terminal's external ID for the existing HTTP/token/score validator. It leaves durable worker receipts unchanged and returns both `native_request_id` and `external_request_id` in the joined result. The HTTP validator requires the response ID to equal that external ID and rejects position gaps or duplicates. The join does not infer the mapping from an ID prefix or change vLLM's request-ID randomization.

## Remaining admission gates

This is fixture evidence only. It does not prove the staged V2 worker and native terminal hook load into an isolated live API/PP3 service, that worker/native/HTTP receipts cover a complete natural call, or that resident base and adapter weights are the intended checkpoint and policy version. The V2 request metadata dictionary still retains registrations after a terminal event; lifecycle cleanup or a bounded-service policy requires separate review before K=6 collection. Actual stream ordering, final-token handling, numeric score parity, per-token tap cost, compactor calls, reward, update, resume, and the 32,768-input plus 32,768-output target remain unqualified. Keep the live natural-call and #5 K=6 rollout gates closed pending independent review and a separately authorized bounded lease.
