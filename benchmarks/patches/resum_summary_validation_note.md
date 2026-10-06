# Summary validation patch

`resum_summary_validation.patch` is deliberately unapplied while the inference campaign is frozen. It changes only `benchmarks/resum_context.py` and `benchmarks/tests/test_resum_context.py`.

The patch rejects a summary when the response reaches its output limit, begins with visible `<thought>`/`<think>` text, has an unclosed code fence, or is empty. It retries once with a distinct corrective instruction and rechecks the token budget before the call. It records each rejected request, its content, finish reason, and known token costs. A failed HTTP attempt remains in the request log but adds no token cost without a response. An accepted compaction event records its finish reason. A rejected attempt uses `request_kind=summary_rejected`, so `resum_training.request_compaction_map` does not treat it as an accepted compaction. If retry fails, `summary_error` is logged and the agent receives no malformed summary or subsequent model call. The summary prompt asks for at most 1,500 tokens under the unchanged hard 2,048-token cap.

Verification against the frozen files:

```text
git apply --check benchmarks/patches/resum_summary_validation.patch  # passed
uv run -m pytest benchmarks/tests/test_resum_context.py -q          # 10 passed in 1.03s
```

The tests ran from an isolated `/tmp` copy with the patch applied. They cover output-limit, visible-thought, and unclosed-fence correction; two bad responses failing closed; request-kind accounting; and the preexisting context tests. The live `benchmarks/resum_context.py` remains at frozen SHA256 `a780fb57e99cb4fc7ffccfb55f2f8279b3adbb949dcb9341ecf5c85d62e59310`.

## Native 32k targeted recheck

After the campaign releases GPUs, apply the patch and start the same QAT base model on a native `--max-model-len 32768` server. Save the actual serving configuration as JSON and confirm `/tokenize` is reachable. Use a new result root; do not resume or overwrite the smoke episodes. With the running server URL and configuration path set, run:

```sh
resum_api_base=http://127.0.0.1:8010/v1
resum_server_config=/absolute/path/to/native32k_server_config.json
for resum_task in rich_4070 fastapi_14459; do
  uv run benchmarks/run_one.py \
    --model gemma-4-31b-it-qat-w4a16-ct --harness mini-swe-agent \
    --instance "$resum_task" --base-url "$resum_api_base" \
    --server-config "$resum_server_config" \
    --output-dir "benchmarks/results/resum/resum-native32k-summary-guard/summary32k/$resum_task" \
    --history-mode summary --context 32768 --compaction-threshold 24576 \
    --summary-max-tokens 2048 --max-output-tokens 8192 \
    --temperature 0.6 --top-p 0.95 --seed 42 --max-steps 60 \
    --tool-timeout-seconds 300
done
```

`rich_4070` targets the malformed smoke compaction; `fastapi_14459` had two well-formed smoke compactions and checks ordinary continuation. For both runs, inspect `context_events.jsonl`, `context_requests.jsonl`, `llm_requests.jsonl`, `trajectory.json`, and `result.json`. Require no accepted summary with `finish_reason=length`, visible thought preamble, or unclosed fence; no context reservation over 32,512 tokens; preserved tool-call/result pairs; and correct grader outcome reporting. A rejected first attempt is acceptable only if the corrective attempt passes validation; record the extra request and tokens. Stop and investigate if either episode reports `summary_error` or native serving rejects a request. These two reruns are a mechanism check, not a repair-rate estimate.

## Patch interaction

The older `resum_adapter_capture.patch` also edits `_summarize`, so direct `git apply` conflicts in **both** orders. Use this deterministic sequence against the frozen baseline instead:

```sh
git apply benchmarks/patches/resum_summary_validation.patch
git apply benchmarks/patches/resum_adapter_after_summary.patch
git apply benchmarks/patches/resum_adapter_rank32_check.patch
uv run -m pytest benchmarks/tests/test_resum_context.py \
  benchmarks/tests/test_resum_collect.py benchmarks/tests/test_resum_adapter.py -q
```

Do not also apply `resum_adapter_capture.patch`; `resum_adapter_after_summary.patch` carries its runner, context, collector, and test changes, rebased onto summary validation. The rank-32 patch remains separate and applies third. In a fresh `/tmp` replay, all three applied cleanly and the focused suite passed **23 tests in 1.92 seconds**. The integrated test checks that a rejected updated-policy summary uses the frozen base alias/checkpoint and creates no extra trainer compaction boundary. The `run_one.py` and `resum_collect.py` bytes after the second patch match the original adapter-capture patch exactly.
