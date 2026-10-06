# Live sampler binding v1: CPU contract and integration point

**Status:** CPU validation only. No live worker, HTTP server, GPU, Docker,
model or dataset was opened. This does not establish behavior density for a
natural rollout or qualify the 32,768-input plus 32,768-output call.

## Source-backed path

Installed vLLM is 0.30.0 in `benchmarks/.venv`. Its source pins are:

| Installed file | SHA256 | Relevant path |
| --- | --- | --- |
| `vllm/v1/worker/gpu_model_runner.py` | `87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51` | `_sample:3658–3687`, `_bookkeeping_sync:3689–3843` |
| `vllm/v1/engine/output_processor.py` | `e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329` | final cumulative output and native reason, `:401–443`, `:629–750` |
| `vllm/entrypoints/openai/chat_completion/serving.py` | `ea1f76074a9587c8054f54d30a6ba748b6a5fc4d90dd82c801504505c1da1f92` | `chatcmpl-` request ID `:281–349`, HTTP choice and possible `stop` to `tool_calls` mapping `:1068–1098`, final usage/ID `:1119–1174` |

The ordinary worker branch is `GPUModelRunner._sample` with
`spec_decode_metadata is None`. `_bookkeeping_sync` then masks discarded
samples, materializes valid IDs/logprob lists, copies request IDs, and appends
committed IDs to `self.requests[req_id].output_token_ids`. The OpenAI chat
serving layer returns the same single-request ID in the final HTTP response,
but can rename a native `stop` to `tool_calls`. The output processor retains
the native finish and stop reasons before that rename.

## Implemented CPU join

`adapters/live_sampler_binding_v1.py` provides:

- `bind_worker_step`: checks a request ID and row mapping, one ordinary
  synchronous committed token, selected-score token ID from the same
  `SamplerOutput` row, and the effective neutral sampler settings via
  `live_sampler_density_capture_v1.capture_step`. It records absolute output
  position, raw model score and conditional sampling density.
- `bind_http_completion`: checks the explicit HTTP request controls against
  each worker step's observed `SamplingParams`, final HTTP request ID/status,
  one cumulative choice, consecutive output positions, every token ID and
  selected raw score, usage and terminal reason. It accepts the HTTP
  `tool_calls` spelling only when the separately observed native reason is
  `stop`. The existing terminal validator rejects native `abort`, `error`,
  `repetition` and unknown endings. It requires `token_id:<id>` score rows,
  which needs `return_tokens_as_token_ids=true`.

The helper stores no prompt text or tool content. An HTTP body alone cannot
attest effective worker settings, raw sampler scores, discarded tokens or the
native finish reason. The helper does **not** implement a live hook and its
arguments remain caller supplied until independently observed in a service.

## Exact prospective live hook

A minimal versioned hook must observe the serving layer's assigned
`request_id` and parsed effective `SamplingParams`, then the resident worker's
`_sample` ordinary branch and `_bookkeeping_sync` after valid sampled IDs are
known. At that worker point, bind `self.input_batch.req_ids[row]`,
`self.requests[req_id].sampling_params`, actual `sampling_metadata`,
`SamplerOutput` selected ID/score for the row, post-discard committed ID, and
`len(req_state.output_token_ids)-1` after append. Reject async scheduling,
speculative rejection sampling and forced trace replay for this first route.
The engine output processor must independently bind the same request ID to
the native final reason and final cumulative token IDs; the nonstream chat
response supplies returned IDs, selected scores and usage. A reviewed receipt
transport across worker/engine/frontend processes and live worker/checkpoint/
adapter identity are still required. This hook cannot be achieved by merely
reading a saved HTTP response or server launch configuration; no installed
vLLM file was edited here.

The prospective hook must prove no sampled step was omitted and record
failed/absent calls in the six-attempt denominator. It must pin source bytes,
endpoint owner, worker PID/start/cgroup, exact checkpoint and LoRA digest,
request ID, prompt ID digest/length, row/position and terminal event. Until a
natural complete call passes that gate, these CPU joins are only validation
logic. The separately reviewed `live_sampler_density_capture_v1` neutral
rule and terminal whitelist remain conditional on those observations.

## CPU tests

Command: `timeout 90s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p 'test_live_sampler_binding_v1.py' -v`

The tests use CPU tensors and actual vLLM `SamplingParams` and
`SamplingMetadata` objects with a fake sampler output. They cover repeated
equal token IDs with distinct scores, score permutation, wrong worker row,
uncommitted/discarded token, speculative/async route, output position gap or
duplicate, missing terminal ID, HTTP identity/status/control drift and native
error/abort/repetition/unknown endings. No filtering kernel or live request is
executed. The initial test run exposed only float32-versus-Python literal
rounding in an assertion; the tolerance was corrected before final testing.
