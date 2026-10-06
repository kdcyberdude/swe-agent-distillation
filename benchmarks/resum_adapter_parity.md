# ReSum adapter serving parity gate

This opt-in gate compares selected next-token log probabilities from the
trained HF policy with a running vLLM BF16 base plus rank-32 LoRA adapter. It
does not start a model, allocate GPUs, or change rollout data.

## Stage 1: capture the trained HF policy

For the real three-rank `train-step`, apply
`resum_train_step_one_task_diagnostic_candidate.patch`, then
`resum_train_step_skip_zero_advantage_candidate.patch`, then
`resum_post_update_hf_capture_candidate.patch`. Add
`--capture-post-update-hf` to the training command. Immediately after the
adapter export/reload check, all ranks score the same first 128 tokens from
the shortest real rollout segment; rank 0 writes
`OUTPUT/hf_post_update_capture.json`. The artifact records the source task,
rollout, segment, exact token IDs and target positions. This forward has no
gradient or optimizer step. The training process reuses the verified base
checkpoint digest instead of hashing the base again. Keep the resulting
adapter and capture together for Stage 2.

After `load_adapter(policy, adapter_dir)` and `verify_adapter_reload(...)` in a
non-distributed process that already holds the trained policy, you can also
capture a short token-ID prompt manually:

```python
from pathlib import Path
from resum_adapter_parity import write_hf_capture

write_hf_capture(
    policy,
    base=Path("/home/kd/Desktop/proj/gemma_swe/models/gemma-4-31b-it"),
    adapter=Path("/path/to/exported/adapter"),
    input_ids=[2, 105, 107, 106],
    positions=[1, 2, 3],
    output=Path("/path/to/parity/hf_capture.json"),
)
```

Use the actual short prompt and a few target positions. A position `p` scores
token `input_ids[p]` from the preceding hidden state. The helper assumes its
caller has loaded the exported adapter into the policy; it cannot independently
inspect a sharded live policy. Capture from the same already-loaded training
process if a separate 31B HF load is too costly. The capture records the exact
IDs, BF16 dtype, selected HF logprobs, full base checkpoint digest, adapter
tensor SHA, and adapter file SHA. Keep this capture as a separate artifact.

## Stage 2: check the existing serving process

Start the BF16 base with `serve_model.py` and
`--enable-lora --max-lora-rank 32 --lora-module ALIAS=/path/to/exported/adapter`
in a separate, explicitly authorized session. Then run:

```sh
benchmarks/.venv/bin/python benchmarks/resum_adapter_parity.py \
  --base /home/kd/Desktop/proj/gemma_swe/models/gemma-4-31b-it \
  --adapter /path/to/exported/adapter \
  --server-config /path/to/server_config.json \
  --capture /path/to/parity/hf_capture.json \
  --base-url http://127.0.0.1:8000/v1 \
  --alias ALIAS \
  --mean-limit 0.1 --max-limit 0.3 \
  --output /path/to/parity/gate.json
```

The limits above are **examples**, not validated Gemma 4 tolerances. Select
and record the limits before interpreting a result. The command exits 0 only
when both absolute-error limits pass. Numeric failures still write `gate.json`
with per-position errors and provenance. Provenance and API-shape failures
raise an error before writing a result.

The vLLM request uses `/v1/completions` with the integer ID prompt,
`add_special_tokens=false`, `echo=true`, `max_tokens=0`, `prompt_logprobs=1`,
and `return_token_ids=true`. The checker requires vLLM to echo the same prompt
IDs and return one logprob per prompt token. Its server configuration check
does not prove the remote process is the process that wrote that configuration;
run against the trusted local server and preserve its server log/config beside
the gate artifacts. A passing short-prompt result establishes only that prompt's
selected-token parity; it does not validate long-context training or rollouts.
