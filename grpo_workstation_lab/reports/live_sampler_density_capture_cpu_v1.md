# Live sampler density capture v1: CPU implementation

**Scope:** read-only capture/validation adapter for the separately labeled
`IMPORTANCE_V1` arm. This is CPU implementation evidence, not a live worker
witness, behavior rollout, original v3 parity repair, or optimizer admission.
The user's 32,768-input plus 32,768-output single-call gate remains open.

## Observed installed source

- `benchmarks/.venv` has vLLM 0.30.0. Installed
  `vllm/v1/sample/sampler.py` SHA256
  `f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216`
  computes raw selected model logprobs before processors, masks, penalties,
  temperature and top-k/top-p (`Sampler.forward`, lines 81–143;
  `Sampler.sample`, lines 246–290). Thus returned raw scores are a sampling
  density only under neutral effective settings.
- Installed `vllm/v1/worker/gpu_input_batch.py` SHA256
  `18cf455c9d0eea61cc581c7932f2e6cd09786914e82dd35eef1c1430da359a0f`
  maps request parameters into effective temperature, top-p, top-k and
  penalty metadata (lines 389–432). The ordinary sampler call is in
  `vllm/v1/worker/gpu_model_runner.py:3664–3673`, source SHA256
  `87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51`.
- `vllm/v1/engine/output_processor.py:629–750` makes the final completion
  including finish and stop reasons; `:401–443` constructs returned token IDs
  and logprobs. The detokenizer can hide stop text while retaining its sampled
  token ID (`vllm/v1/engine/detokenizer.py:108–127`).

## Adapter contract and exact integration point

`adapters/live_sampler_density_capture_v1.py` exposes `capture_step` and
`finish_call`. A future **versioned, reviewed** worker hook at the ordinary
`GPUModelRunner._sample` sampler call must bind each request ID to its batch
row, take the actual `SamplingParams` and `SamplingMetadata`, the committed
sampled ID and the corresponding raw selected score from `SamplerOutput`,
and call `capture_step` once per token. It must pin the installed source,
worker/unit/checkpoint/adapter identity and prove this was natural, ordinary
decode rather than forced trace replay or speculative rejection sampling.
The output processor hook must call `finish_call` on the complete response
using exact returned IDs, usage, finish reason and stop reason. Both hooks
must save hash-linked per-call receipts before any training ingestion.

`capture_step` records actual requested and effective temperature, top-p,
top-k and presence/frequency/repetition penalties. It marks sampling density
equal to the raw model score only for the source-backed neutral case. Active
filters, masks, logits processors, thinking budget, speculative IDs, greedy
selection, min-p, min-tokens, logit bias or request extensions make density
unavailable. `finish_call` rejects unavailable density, missing terminal
decision, usage mismatch, or any sampled/returned ID difference, including a
hidden EOS/stop token. It returns separate raw-model and sampling arrays.
The independent CPU review found that v1 initially accepted any nonempty
finish reason, including `error` and `bogus`, as clean. The repaired
`finish_call` accepts only installed vLLM 0.30 `stop` and `length`; it raises
with the reason for `abort`, `error`, `repetition` and unknown strings. The
installed `FinishReason` enum is in `vllm/v1/engine/__init__.py:39–68`.
The future group controller must record every rejected terminal call as an
incomplete attempt in the six-attempt denominator; this helper does not save
attempt records itself. Repetition has no admitted clean-call policy.
This deliberately does not estimate transformed density from the returned raw
score. No prompt text, model secret, verifier content, daemon access or GPU
operation is in the adapter.

The adapter alone cannot establish that external inputs came from one live
worker and one request, that no token was omitted before `capture_step`, or
that every six-attempt call was captured. Those bindings and a complete
natural six-way run are required live gates. There is no claim that the
archived #5 FIRST call meets them.

## CPU verification

Command: `timeout 90s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p 'test_live_sampler_density_capture_v1.py' -v`

Result after terminal repair: **7 passed**. The neutral fixture uses the installed vLLM sampler on
CPU logits and retains a terminal token. Temperature and presence cases use
the installed sampler and reject raw-as-behavior density. Top-p/top-k cases
use actual `SamplingParams` and `SamplingMetadata` fakes but do not execute
the GPU filtering kernels; they validate effective-setting rejection only.
Other tests reject request/worker metadata mismatch, masks/processors,
missing or duplicated terminal IDs, missing finish reason and wrong logprob
mode. The added adversarial test accepts `stop`/`length` and rejects
`error`/`abort`/`repetition`/`bogus`. The first test run failed only because float32 effective top-p was
compared to Python 0.8 with exact equality. The comparison now uses a
1e-6 relative tolerance; the bounded rerun passed.

No GPU, Docker, service, dataset or model weight was accessed by this work.
