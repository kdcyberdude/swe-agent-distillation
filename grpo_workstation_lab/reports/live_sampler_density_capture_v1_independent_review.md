# Live sampler density capture v1: independent CPU review

**Reviewed 2026-09-29 01:29 UTC. Verdict: narrow CPU sampler fixture PASS; live behavior-density and rollout admission CLOSED.** The neutral raw-model-equals-sampling-density rule is supported by the installed vLLM 0.30 source and the six CPU tests. This adapter is not a live worker hook or a complete-call witness. Its terminal validator also accepts an error completion as successful, which must be corrected before its result can be ingested as a clean call.

## Exact reviewed bytes and commands

| Artifact | SHA256 |
| --- | --- |
| `adapters/live_sampler_density_capture_v1.py` | `d12735334ef342359ed7bd19f7867281b6e50f01b2ee54ea6e44dffc4cf3d0d8` |
| `tests/test_live_sampler_density_capture_v1.py` | `af72d9a24374c1804ca05199151ae8732358a6f9d6b31f89471b359bc23a5126` |
| `reports/live_sampler_density_capture_cpu_v1.md` | `a9c6454752e328dbfa6b3af044d42221d98176c80862dc424db977b3dc2beb50` |

Commands run from `/home/kd/Desktop/proj/gemma_swe`:

```text
sha256sum grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py grpo_workstation_lab/tests/test_live_sampler_density_capture_v1.py grpo_workstation_lab/reports/live_sampler_density_capture_cpu_v1.md
benchmarks/.venv/bin/python -c 'import vllm; print(vllm.__file__); print(vllm.__version__)'
timeout 90s benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p 'test_live_sampler_density_capture_v1.py' -v
```

Observed vLLM version `0.30.0`; **six tests passed** in 2.315 seconds. The installed `vllm/v1/sample/sampler.py` SHA256 is `f95805b2c6d06218c724826aa5f881a606e8d0a534a566aee7c85948520dd216`; `vllm/v1/worker/gpu_input_batch.py` is `18cf455c9d0eea61cc581c7932f2e6cd09786914e82dd35eef1c1430da359a0f`; `vllm/v1/worker/gpu_model_runner.py` is `87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51`; `vllm/v1/engine/output_processor.py` is `e47b86cd69ce1c1e3f53dac655eaa75c32a4057d10f4a1db16bb83a397f2a329`; `vllm/v1/engine/detokenizer.py` is `213d71cf6eefcea061b28b656cf8a08af60c9f3513403e724b16876995f3de93`.

The additional adversarial CPU call was:

```text
benchmarks/.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, 'grpo_workstation_lab/adapters')
from live_sampler_density_capture_v1 import finish_call
step = {'sampled_token_id': 7, 'raw_model_logprob': -1.0, 'sampling_logprob': -1.0}
for reason in ('error', 'bogus'):
    print(reason, finish_call(steps=[step], returned_ids=[7], finish_reason=reason, stop_reason=None, completion_tokens=1)['status'])
PY
```

Observed `error complete_neutral_density` and `bogus complete_neutral_density`.

## Source and behavior findings

1. **Raw model score versus behavior density: correct narrow rule.** Installed `Sampler.forward` computes raw logprobs before allowed-ID masks, bad words, logits processors, penalties, temperature and top-k/top-p (`sampler.py:81-105, 244-298, 380-417`). The adapter emits an actual sampling logprob only when the observed/requested settings are neutral and otherwise returns `None`; `finish_call` rejects that unavailable density. This avoids treating a raw score from a transformed distribution as the behavior probability. The neutral CPU test runs the installed `Sampler(logprobs_mode="raw_logprobs")`, checks that the returned logprob-token ID is the sampled ID, and tests the terminal array interface. The top-p/top-k cases use metadata fixtures because the installed filtering kernels do not run on CPU; they establish rejection only, not transformed-density numerical correctness.

2. **Effective setting provenance is conditional on a future hook.** `GPUInputBatch` copies request temperature/top-p/top-k/penalties into worker batch state (`gpu_input_batch.py:389-432, 856-959`). The adapter compares several request values to the observed metadata row, checks neutral `min_p`, and conservatively rejects masks, bad words, processors, thinking budget, speculative IDs and several request extensions. Batch-wide `no_penalties`, top-p/top-k presence and processor lists can reject an otherwise neutral row in a mixed batch; this is a safe false negative. The CPU fixture manually constructs `SamplingMetadata`, so it cannot prove live row-to-request binding, actual `Sampler.forward` mode or any request's effective model/adapter identity. A real hook must capture the **effective** mode, including an override, and prove the raw score is taken from that row's sampled-token entry in `SamplerOutput`, with logprobs actually requested. The adapter's scalar arguments alone cannot attest any of these facts.

3. **Terminal failure closure requires a fix.** `finish_call` (`adapters/live_sampler_density_capture_v1.py:105-124`) accepts any nonempty string as `finish_reason`, including `error` and invented values. Installed vLLM explicitly defines `STOP`, `LENGTH`, `ABORT`, `ERROR`, and `REPETITION`; `ERROR` is a retryable internal failure (`vllm/v1/engine/__init__.py:47-68`). The adversarial call above demonstrates the false `complete_neutral_density` status. Reject error/abort and unknown reasons at the clean-call boundary, with any unusual terminal class handled by a prospective explicit policy. Record incomplete/error/timeout calls as failures rather than quietly omitting them from the six-attempt denominator. The existing tests exercise a missing reason but do not exercise error, abort or an unknown reason.

4. **ID equality is useful but does not prove exact per-token score alignment.** `finish_call` compares the supplied sampled-ID list, supplied returned-ID list and supplied completion count, including the last ID. Installed detokenization retains the sampled stop-token ID even when it omits stop text (`detokenizer.py:108-127`), and `CompletionOutput` can expose cumulative final token IDs (`output_processor.py:401-443`). The current test supplies both lists itself; it does not pass through output processing or a hidden-stop response. Repeated equal token IDs could conceal swapped score rows, and the adapter carries neither request ID nor absolute output position. A live witness needs request ID, output offset, sampled ID and raw selected score bound at the same sampler row; then an independently observed *final cumulative* engine output and usage must be compared across every position, including the terminal token. Streaming deltas or text alone are insufficient.

5. **Ordinary natural sampling is still unproved.** The ordinary path is `GPUModelRunner._sample` calling `self.sampler` only when `spec_decode_metadata is None`; otherwise it calls rejection sampling (`gpu_model_runner.py:3664-3689`). The adapter has no hook and cannot distinguish a forced trace, speculative acceptance, a synthesized scalar, or a missing sampling step. The future hook must prove the ordinary path and account for every committed sampled token, including the terminal one, from the resident worker through output processing. The report appropriately labels the present work CPU-only and does not promote the archived #5 first action.

## Precise live gate for `IMPORTANCE_V1`

Before a rollout can supply a behavior denominator, freeze and independently review a versioned integration and its source hashes. For each call, save a hash-linked receipt that binds exact checkpoint SHA, quantization/config, rank-32 adapter or explicit zero adapter, worker UUID/PID/start/cgroup, request ID, effective `SamplingParams`, effective sampler mode, batch row, prompt-ID digest and exact prompt length. At each ordinary sampler invocation, capture the committed sampled ID, selected raw logprob and output position from the same `SamplerOutput` row; reject speculative/forced routes and any nonneutral transform until an independently verified transformed-density implementation exists. For every terminal request, compare every captured position with the final cumulative engine token IDs and completion usage, include hidden stop/EOS IDs, record the native finish/stop reasons, and reject error, abort, missing, duplicate, partial and unmatched calls. Demonstrate worker-to-output and receipt integrity on a natural complete call, including an actual terminal event, with negative tests for wrong row, repeated-ID score permutation, missing terminal token and error finish.

The first candidate then needs six complete, clean, equivalent-reset #5 (`fastapi_14301`) attempts from one immutable behavior policy, with all calls and failures counted, no selective retry, exact token/action masks, actual per-token behavior densities, rewards and provenance. The separate surrogate contract in `configs/importance_surrogate_v1.json` still requires independent gradient/mask/segmentation evidence, all-action support screening, learner correctness, natural-context backward and a reviewed optimizer launch. This route is an explicitly different clipped off-policy objective; it does not repair frozen v3 serving/learner parity. A short call or CPU fixture does not qualify the user's **32,768 input plus 32,768 generated output** single-call target; the combined 65,536-token and compaction gates remain separate.

No GPU, Docker, service, model load, learner artifact or frozen `LEARNERSUFFIXV1` file was touched in this review.
