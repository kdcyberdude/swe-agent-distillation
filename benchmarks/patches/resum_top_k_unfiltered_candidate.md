# BF16 training collection: explicit unfiltered sampling candidate

This candidate is **unapplied**. It changes only `benchmarks/run_one.py`, and
only BF16 `gemma-4-31b-it` calls made with `--capture-training-data` acquire
`top_k=0`. Both agent and summary calls carry the setting in their vLLM
request bodies. QAT calls and non-training runs retain their existing settings.
The selected-token logprobs remain vLLM's raw logprobs; with temperature 1,
top-p 1, and top-k disabled, they match the sampling distribution absent other
request-specific logit processors.

- Patch: `resum_top_k_unfiltered_candidate.patch`
- Baseline `benchmarks/run_one.py` SHA256:
  `976d5a19d07ceb02d8de975b5a0d5dd216f9ac42d414d2318f5a65c3ce46c484`
- Patched `benchmarks/run_one.py` SHA256:
  `ca12c25f193b46053e45bbc5891f53eab7b7f08717b45b14b6f1487cbb31b8da`
- Patch SHA256:
  `6f4db3ac435804fa5350bf9ca4d805e21d8884997fcf57555b38f3a413708c2b`

The pinned vLLM 0.30.0 `SamplingParams` prefers `top_k=0` to disable the filter
(`sampling_params.py`, `_verify_args`). The server's model generation config
currently sets `top_k=64`, but an explicit request value overrides that
default. For additional server-side clarity, a **fresh BF16-only** serving
launch can use `--generation-config vllm`; that launch requires its own new
server configuration snapshot and hash. The request override above remains
necessary to make the exact forwarded `top_k=0` visible in telemetry.

## Recollection and gate

Apply the patch only in an isolated checkout or after source-frozen campaigns
finish. Use a new collection root, server config snapshot, and manifest. The
collector's `collection_manifest.json` already records the SHA256 of
`benchmarks/run_one.py`, the BF16 checkpoint digest, and the server config
SHA256; check that its `code_sha256` entry equals the patched hash above. Do
not reuse the existing `training_collection` or `training_collection_rich_4079`
manifests or completed run directories: those were generated with top-k 64.

Before preparing trainer input, check every `model_call_started` event in each
new `llm_requests.jsonl`: both `requested_parameters.top_k` and
`forwarded_parameters.top_k` must be `0`, including summary calls. Check that
agent call counts match `training_calls.jsonl`, that each call's `sampling`
records `top_k=0`, and that the normal exact-token, grader, checkpoint, and
server checks pass. Recollect all task groups intended for the update, not
just #129, because the earlier BF16 base rollouts share this defect. Keep
the old artifacts for audit, but exclude them from exact-ratio GRPO input.

CPU verification:

```sh
git apply --check benchmarks/patches/resum_top_k_unfiltered_candidate.patch
benchmarks/agent-env/bin/python benchmarks/patches/test_resum_top_k_unfiltered_candidate.py
```

The test applies the patch without fuzz to a temporary copy of the pinned
source, checks BF16-only agent and summary settings, and sends both through
LiteLLM and the telemetry proxy to a local mock upstream. It does not start
vLLM or use a GPU.
