# Native 32k summary diagnostic proposal

Use `resum-native32k-summary-diagnostic-v1` only after the summary telemetry fix is reviewed and all GPU services and the infrastructure probe have exited. This is a two-episode diagnostic, separate from the 24-episode smoke and the four-episode compatibility report. It makes no causal quality comparison.

1. Review and freeze the patched `benchmarks/resum_context.py`. Its successful `compaction` event must include `finish_reason`, `input_tokens`, and `output_tokens`. Record its literal SHA256 as `POST_PATCH_CONTEXT_SHA256` in the command below. Verify `gemma-swe-resum.service` and the probe service are inactive and GPU compute PIDs have cleared.
2. Dry-run the proposed controller:

   ```sh
   benchmarks/agent-env/bin/python benchmarks/patches/native32k_summary_retest.py --expected-context-sha256 POST_PATCH_CONTEXT_SHA256
   ```

3. When GPU use is authorized, run the same command with `--run`. The controller holds `.scheduler.lock`, checks the other services and foreign GPU processes, starts one QAT server on GPUs 0, 1, 5 at port 8010 with an actual 32768-token model limit, runs the episodes sequentially, and stops its server and containers. It uses seed 42, temperature 0.6, top-p 0.95, 8192 maximum output tokens, a 24576 compaction threshold, 2048 summary tokens, 60 steps, a 300-second per-tool deadline, a 5400-second episode deadline, and one infrastructure attempt per task. GPU 6 is unused.
4. Inspect `benchmarks/results/resum/resum-native32k-summary-diagnostic-v1/report.json`, the isolated `summary32k/<task>/result.json`, `context_requests.jsonl`, `context_events.jsonl`, and `llm_requests.jsonl`. The fixed tasks are `rich_4070` and `httpx_3672`. In the smoke, each had two compactions; `httpx_3672` was graded resolved. Each retest must complete with at least one compaction, a `stop` finish reason and positive token accounting for every summary, no request above 32768 including reserved output, an agent exit status, and a Boolean grade. Failure of these checks is recorded as diagnostic failure; it does not trigger another attempt or alter the smoke results.

The manifest records the full post-fix code hashes, exact plan, both jobs, the smoke manifest hash, and the native-32k compatibility report hash. A changed manifest requires a new experiment ID. If stochastic trajectory changes lead to no compaction, record that outcome as inconclusive and design a separate forced-compaction diagnostic; do not silently lower the threshold or rerun for a favorable score.
