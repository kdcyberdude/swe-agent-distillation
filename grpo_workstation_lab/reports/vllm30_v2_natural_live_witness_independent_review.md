# Independent CPU review: NATURAL0 live witness

**Verdict: conditional CPU PASS for one zero-adapter natural-call identity witness; no live result.** This review did not start a GPU job, Docker environment, or service. The witness is diagnostic only and cannot qualify a K=6 GRPO update, compaction, or the 65,536-token call.

## Reviewed bytes and checks

- `adapters/vllm30_v2_natural_live_witness_v1.py`: SHA256 `0d37ceb5ea871f30efcd87597097c0d2472e997db5af6783e39afdfa42b7594a`.
- `tests/test_vllm30_v2_natural_live_witness_v1.py`: SHA256 `d929f980c7b82303dfbe723d7ba8e8c19f8f0fed60d539099ecfddf55978e88a`.
- `python3 -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_natural_live_witness_v1.py` → **10 passed**. The local-pin fixture checked the saved full-file preflight receipt and nine selected safetensors slices; this review did not rehash the 23-GB file.
- `benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_capture_tap_v1.py -v` → **17 passed**, including randomized internal/external request-ID join and selected raw-score receipt tests. A combined `python3 -m pytest` invocation for this tap could not collect because system Python lacks vLLM; the project venv unittest command passed.

## Contract assessment

Pre-request attestation checks the exact unit, cgroup, invocation, main PID, listener ownership, cgroup member PIDs and process starts, and the three selected GPU UUIDs in PP rank order. It checks activation and pinned staged worker imports for each live PID, then matches each resident receipt to that PID, boot ID, invocation, selected source tensor slices, QAT W4A16 Marlin metadata, zero loaded LoRA adapters, and rank-32 capacity. The pre-call gate rejects any request receipt or actor artifact. It samples twice and rejects changed stable process/compute/listener state.

Post-request attestation requires one same-native-ID zero-adapter request receipt per PP rank and the matching resident hashes. It binds the worker step to the last PP PID and the native terminal to a live service PID with the pinned staged output-processor import. It compares the exact frozen task-#5 tokenize/action bodies, the 1,302 live tokenizer IDs, HTTP body hashes, and the existing worker/native/HTTP completion validator. Native and external IDs may differ and are joined through the terminal receipt. Missing rank, LoRA drift, wrong invocation/PID and foreign terminal-PID fixtures reject as expected.

## Live limits and admission conditions

The witness proves selected resident tensor bytes and quantization structure, **not all resident effective weights**. The full-model SHA is a saved preflight hash bound to the same file identity; it is not recomputed while the model runs. One live natural request must still produce all three receipts, one worker score, one terminal, the HTTP response, and a successful post witness. A live failure is a failure of this candidate, not a completed reproduction.

This witness alone does not enforce GPU free-memory reserve, host pressure, endpoint health/model alias, actor deadline, or lease ownership; those must pass the separate actor admission and parent monitor. The fixed primary reward remains the existing verifier's binary 1/0 in six-attempt groups, with zero-variance groups making no update. No shaped reward is used here.
