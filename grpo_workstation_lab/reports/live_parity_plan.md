# Live zero-adapter raw-logprob parity diagnostic

**Status:** CPU implementation and one fixture test only. No new vLLM process, live request, six-rank learner replay, loaded-byte proof, or optimizer admission has occurred. Q0P2's archived-token maximum-delta screen failed at 0.149–0.253 nat; this new capture is a separate diagnostic, not a reinterpretation of that failure (`experiments/Q0P2/parity.json`, `reports/qat_policy_parity_review.md`).

## Contract

1. Parent predeclares a JSON file with exactly three cases named uniquely and kinds `ordinary`, `tool_template`, `sliding_gt1024`. Each has audited integer `prompt_token_ids` (2–2048 tokens), `max_tokens` (1–32), and a nonempty `origin` recording messages, template/tool inputs and tokenizer preparation. Tool case origin must include `tools`; boundary case must exceed 1,024 prompt IDs. These are diagnostic lengths; they do not qualify 32K+32K or compaction. The caller should preserve the complete input JSON and tokenizer/template derivation. The capture does not independently reconstruct template IDs from origin metadata.
2. Parent launches a **new** vLLM 0.30.0 service from the exact local `models/gemma-4-31b-it-qat-w4a16-ct` QAT source, with explicit `--logprobs-mode raw_logprobs`, no `--lora-modules`, and a saved server config of the form Q0S used. Use the established PCI GPU allocation and service/resource scheduler. `server_identity.capture` verifies source disk digest `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`, config, tokenizer/template hashes, `/models`, server PID start ticks and argv. This remains configuration-and-disk attestation; serving **loaded bytes are not established**. Capture also saves server/descendant PID/start references and startup hashes of the vLLM entry script, model config, completion protocol and serving source.
3. `live_parity_capture.py` calls the locally verified vLLM 0.30 `/v1/completions` endpoint with integer prompt IDs, `add_special_tokens=false`, `echo=true`, `prompt_logprobs=1`, `logprobs=1`, returned IDs, temperature 1, top-p 1, top-k 0, explicit `watermarking=false`, one completion and fixed seed. It stores every request field, exact echoed prompt/output IDs, all selected prompt/output logprobs, response ID/fingerprint/usage, and fails on missing or shifted IDs/logprobs or process-tree change. The first prompt token has no causal probability. The installed source confirms `--logprobs-mode` (`vllm/engine/arg_utils.py:918`), raw semantics (`vllm/config/model.py:259-269`), the otherwise true watermarking default (`vllm/entrypoints/openai/completion/protocol.py:78`), and echo/ID/logprob response construction (`vllm/entrypoints/openai/completion/serving.py:521-590`). These are code observations, not live endpoint proof for a future process.
4. Separately, under a parent six-GPU lease, `live_parity_replay.py` rehashes the QAT source and tokenizer/config, builds six rank-32/alpha-64 FSDP learners with QAT-effective weights and math SDPA, and assigns each of the three cases to two ranks. It scores every prompt token after the first and every generated token with the learner's softcapped full-vocabulary log-softmax. The output preserves per-token signed/absolute deltas and sequence mean, p95, maximum and sum; reports CUDA reserved peaks by rank. The **predeclared provisional screen** is mean absolute ≤0.02 and maximum absolute ≤0.10 nat per sequence, unchanged from Q0P2. The result always says `qualified_for_optimizer=false` and `loaded_serving_bytes_verified=false`, regardless of screen outcome.

## Commands and allocation request

Parent first reconciles current jobs and leases, chooses a new unused experiment/output directory, and archives resolved commands, stdout/stderr, exit codes, elapsed time, GPU/host telemetry and all input/source hashes. Example commands after the new service is ready, with paths/PID replaced from its saved launch:

```sh
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/live_parity_capture.py \
  --cases NEW_EXPERIMENT/predeclared_cases.json \
  --server-config NEW_EXPERIMENT/server_config.json \
  --base-url http://127.0.0.1:8021/v1 --pid SERVER_PID \
  --output NEW_EXPERIMENT/live_capture.json

QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  benchmarks/.venv/bin/torchrun --standalone --nproc_per_node=6 \
  grpo_workstation_lab/adapters/live_parity_replay.py \
  --capture NEW_EXPERIMENT/live_capture.json \
  --output NEW_EXPERIMENT/live_replay.json
```

Serving likely needs the previously demonstrated three 5090 or three 4090 GPUs and a separate bounded service window; six-rank replay needs physical 0–5 and **cannot overlap that server** on the same assigned GPUs. Plan ≥21 GiB used plus 2 GiB reserve per learner GPU, ≥160 GiB host RAM allocation including reserve, 16 CPU threads, 30 minute wall cap, zero Docker slots, telemetry and pressure stop. These are Q0P2 planning estimates, not a measured peak for these cases. The >1,024 boundary forward and 2,048+32 maximum remain unmeasured. Source rehash consumes wall time. Stop on OOM, host pressure or failed ID/logprob check; preserve failed attempt artifacts.

## Remaining qualification

The raw mode launch/config and selected-token comparison narrow the probability-basis ambiguity, but loaded serving bytes need independent attestation; raw semantics need a trusted full-logit calibration. Tool-template provenance is only as strong as the predeclared ID derivation. Before any optimizer update, also pass nonzero-adapter parity, real multi-call/compaction alignment, a safe full-model update, and reward variation. This diagnostic by itself cannot admit an optimizer step.

CPU check: `benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_live_parity.py -v` (one test passed). The fixture checks ID alignment and numerical comparison plumbing; it is not live parity evidence.
