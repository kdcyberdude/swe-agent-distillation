# Task #5 v3 FIRST capture

`capture_v3_first.py` is a prospective, one-call, zero-adapter capture. It has
not run a model or Docker. It requires v3 contract SHA256
`1cc160e353b3ce8c11d041deb7233940037a7174f2fc1de5b4c82c33dfa82bb3`
and the frozen APV2INPUTS SHA256
`41f8772a5901be8a2b9833e9f767e7eaf4ad6aa34b674af0b8bc3d4342bd9793`.
The APV2 input supplies the fixed case and controls. Its messages and token
IDs are only a diagnostic candidate for v3.

Before `/tokenize` or generation, an isolated CPU subprocess enters the real
mini-swe-agent `DefaultAgent.run()` for task #5 and intercepts its first
`model.query()` before LiteLLM HTTP. It uses the held reset's Docker arguments
but never starts or executes Docker: the environment object is attached to
the held container solely for agent construction, and its container ID is
cleared before destructor cleanup. The observation saves the agent's raw and
API-prepared messages, tool schema, approved request controls, source hashes,
held container ID, and post-bootstrap HEAD. Unknown model request controls
abort without being persisted. An external holder unit, Docker-slot lease,
same running container, workspace mount, and host/container HEAD are checked
before and after this dry observation and again around generation.

Live `/tokenize` then returns the exact IDs for the **observed** messages and
tools. The serialized chat request uses those same messages and tools. The
bridge checks the actor's alias, temperature, top-p, top-k, seed, maximum
output, parallel tool-call setting, and token-ID controls against that request
before it is frozen.
The chat request explicitly asks for `top_logprobs=1` instead of the
observed actor's `top_logprobs=0` to obtain selected raw token scores, and
adds vLLM response-format controls (`include_reasoning`,
`skip_special_tokens=false`) for full reasoning/tool-token evidence. These
controlled transforms are recorded; this is a replay through the ordinary
chat endpoint, not a byte-identical LiteLLM HTTP request or proof that the
held agent itself received the sampled completion.

The exclusive pre-action manifest contains the v3 contract's exact reset
field names, reset and observation hashes, observed message/tool hashes,
live prompt IDs, serialized request hashes, sampling/output controls, and
worker-before digest. It is saved and its SHA256 printed before
`/v1/chat/completions`. Original raw `/tokenize` and chat request/response
bodies are kept. Missing generated IDs or per-token raw scores, invalid
reasoning/tool token scores, truncation, changed holder/worker, or HTTP
failure leaves `partial.json` and fails closed. FIRST's natural action token
count and `>=16` result are recorded; the v3 **matrix** requires at least
one natural case with 16 or more IDs, so FIRST alone is not failed for being
shorter. Completed capture has `qualified_for_optimizer=false` and does not
attest resident weight bytes.

Only run after an admitted, **currently active** reset holder and server
lease have been independently reviewed. Populate these variables from their
fresh receipts and server config; old terminal unit names are not valid:

```bash
ROOT=/home/kd/Desktop/proj/gemma_swe
RESET_RECEIPT=/absolute/path/to/live/reset_receipt.json
HOLDER_UNIT=live-holder.service
SERVER_CONFIG=/absolute/path/to/live/server_config.json
SERVER_UNIT=live-server.service
BASE_URL=http://127.0.0.1:8021/v1
OUTPUT_DIR=/absolute/path/to/new/exclusive/capture
GPU_UUID_1=GPU-...
GPU_UUID_2=GPU-...
GPU_UUID_3=GPU-...
$ROOT/benchmarks/.venv/bin/python \
  $ROOT/grpo_workstation_lab/adapters/capture_v3_first.py \
  --reset-receipt "$RESET_RECEIPT" --holder-unit "$HOLDER_UNIT" \
  --manifest $ROOT/grpo_workstation_lab/experiments/APV2INPUTS/manifest.final.json \
  --base-url "$BASE_URL" --server-config "$SERVER_CONFIG" --unit "$SERVER_UNIT" \
  --expected-workers 3 --expected-gpu-uuid "$GPU_UUID_1" \
  --expected-gpu-uuid "$GPU_UUID_2" --expected-gpu-uuid "$GPU_UUID_3" \
  --timeout 600 --output-dir "$OUTPUT_DIR"
```

CPU check: `pytest -q grpo_workstation_lab/tests/test_capture_v3_first.py`.
