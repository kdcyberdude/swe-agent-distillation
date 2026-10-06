# APV2 task #5 action capture helper

CPU-only implementation: `adapters/capture_v2_actions.py`; CPU verification:
`pytest -q grpo_workstation_lab/tests/test_capture_v2_actions.py` (12 passed).
The helper has not sent a generation request. The existing APV2SERVE0 lease
authorized `/tokenize` only; generation needs a separate parent decision.

The helper pins `experiments/APV2INPUTS/manifest.final.json` by its complete
file SHA256 `41f8772a5901be8a2b9833e9f767e7eaf4ad6aa34b674af0b8bc3d4342bd9793`
and selects exactly `APV2-F14301-FIRST` then `APV2-F14301-LONG128`.
It sends the frozen messages and bash tool schema to `/v1/chat/completions`,
with frozen seeds, sampling controls, output limits, reasoning included,
token IDs, and per-token logprobs requested. It checks that the server's
prompt IDs equal the frozen `/tokenize` IDs and that every generated ID has
one aligned finite score. A natural FIRST completion and exactly 128 LONG128
tokens are required. Exact serialized requests, original raw HTTP responses,
parsed scores, worker snapshots before/after, and a failure receipt go into an
exclusive output directory. The snapshot comparison establishes stable process
and configuration identity, not resident tensor bytes.

Installed vLLM 0.30 source evidence:

- `benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/protocol.py:408-424` defines ID-format logprob tokens and returned prompt/generated IDs. Lines 259 and 220-236 expose reasoning, logprob, and sampling controls.
- `.../chat_completion/serving.py:950-985` constructs generated-token logprobs from output IDs, then suppresses metadata when a reasoning parser is active and `include_reasoning` is false. Lines 1093-1095 and 1170-1172 return generated and prompt IDs when requested. Lines 1241-1290 align sampled IDs and scores; absent sampled scores receive a `-9999` placeholder, which the helper rejects.
- `.../vllm/v1/sample/sampler.py:25-54,86-118` computes `raw_logprobs` before minimum-token filtering, penalties, temperature, and top-p/top-k transforms. The helper requires the server's explicit `--logprobs-mode raw_logprobs` and neutral FIRST sampling controls.

An integer-ID `/v1/completions` request using frozen `/tokenize` IDs would
bypass the ordinary chat request and its reasoning/tool parsing. It could be a
useful diagnostic, but would not establish an ordinary actor call. The chat
request can still fail closed if this vLLM build filters a special token's
score or changes rendered prompt IDs. LONG128's `min_tokens=128` alters its
sampling distribution while the requested raw scores remain model scores;
its behavior-policy probability is not independently attested. Neither
resident-weight identity, learner replay parity, reward, nor optimizer
admission follows from this capture.
