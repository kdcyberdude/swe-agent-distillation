# Minimal change outside the lab

At 2026-09-28 15:36 UTC, the orchestrator added one opt-in branch to
`benchmarks/run_one.py::docker_args`. Only subprocesses launched with
`GRPO_LAB_BOUNDED_DOCKER=1` receive `--cpus=2`, `--pids-limit=256`, and a
1-GiB per-file `fsize` ulimit. The existing 8-GiB container RAM limit remains.
The default runner behavior is unchanged. The lab rollout controller is the
only intended caller setting this variable.

The same opt-in variable also adds `top_k=0` to exact-capture agent requests
and records it in each captured call's sampling metadata. The local QAT
`generation_config.json` otherwise defaults to top-k 64. vLLM's installed
`SamplingParams` defines zero as disabling top-k, and a bounded live request
with `top_k=0` returned HTTP 200 on the lab QAT server. Raw server/trainer
selected-token log-probability parity is still an independent correctness gate.

The host's overlay-on-ext4 Docker setup rejects `--storage-opt size=4G` (the
bounded probe exited 125 with the daemon's XFS `pquota` requirement). The
single-file ulimit does **not** enforce a total container write quota. Total
lab output size and Docker root free space must be monitored during bounded
episodes, and an alternative filesystem quota is still an unresolved gate for
large-scale parallel collection.

This source file already had uncommitted work before the lab started; the lab
change is limited to the conditional `lab_limits` expression and list splice.

## Exact-token context opt-in, 2026-09-28

The orchestrator authorized a minimal additional change in `benchmarks/resum_context.py` and its `ContextManager` call site in `benchmarks/run_one.py`. Setting `GRPO_LAB_EXACT_CONTEXT=1` on a summary-mode runner creates `ContextManager(lab_exact_ceiling=True)`; its default remains false. The opt-in requires `context=65536`, sets the context safety margin to zero, rejects `/tokenize` count/token-ID disagreement, caps every pretokenized agent and summary input at 32,768, and caps requested agent and summary output at 32,768. It keeps each complete interaction block together during existing compaction; if bounded observation copies still leave an oversized prompt, it raises before model generation. Without the opt-in, the previous 256-token margin and request behavior remain.

Before edit: `python -m pytest benchmarks/tests/test_resum_context.py -q` → 20 passed. After edit: the same command → 20 passed; `python -m unittest discover -s grpo_workstation_lab/tests -p test_exact_context.py -v` → 4 passed. The focused CPU test shows the difference at a simulated exact 32,768-token prompt: the default requests 32,512 output tokens and the opt-in requests 32,768. It also rejects 32,769 input tokens, rejects `/tokenize` count/ID disagreement, and caps an oversized summary setting at 32,768 output tokens. No GPU, Docker, or model request ran for this change.

This is a request-shaping gate, not proof the server accepts or generates an exact 65,536-token pair. A completion that fills all 32,768 output tokens may leave a large interaction block for the next summary. The current summary builder can fail when one complete interaction cannot fit within the 32,768-token summary input ceiling; it does not split an interaction. The near-limit incremental summary and continued tool execution still need a bounded live test, plus semantic summary review and exact mask replay.

## Incremental compaction opt-in, 2026-09-28

The orchestrator authorized another default-off edit confined to `benchmarks/resum_context.py`. With `GRPO_LAB_EXACT_CONTEXT=1`, the manager now serializes a complete assistant/tool interaction in order and streams it through bounded frozen-summary chunks when the next actor prompt exceeds the compaction threshold. This includes the first complete interaction after a near-limit output. Chunk/source hashes, indices, exact source text and prompt IDs, token counts, retries, elapsed seconds, and final commit status are recorded. The summary and source cursor update only after all chunks and the final timeout-evidence check succeed. The prior default path is unchanged. See `reports/incremental_compaction.md` for records, limits, and the downstream converter incompatibility.

After edit: `python -m pytest benchmarks/tests/test_resum_context.py -q` → 20 passed; `python -m unittest discover -s grpo_workstation_lab/tests -p test_exact_context.py -q` → 4 passed; `python -m unittest discover -s grpo_workstation_lab/tests -p test_incremental_compaction.py -v` → 2 passed. No GPU, Docker, or live model request ran.

## Explicit raw log probabilities, 2026-09-28

The orchestrator added one opt-in flag to `benchmarks/serve_model.py`. A new
server launched with `--raw-logprobs` now passes `--logprobs-mode raw_logprobs`
to vLLM 0.30.0 and records that exact argument in its existing server config.
The flag is absent by default, so prior serving commands retain their behavior.
This makes the probability basis explicit for new live QAT parity captures;
it does not attest resident tensor bytes or repair archived R0SMOKE evidence.
No new server was launched by this source edit.

## Serving tool runtime config side effect, 2026-09-28

The existing `benchmarks/serve_model.py` writes `benchmarks/results/gemma-4-31b-it-qat-w4a16-ct/server_config.json` plus timestamped and GPU-labeled config files at each launch. APV2SERVE0's 18:13 UTC tokenize-only launch therefore wrote those routine runtime files outside the lab and replaced that path's prior latest-config pointer. The exact live config was copied read-only into `grpo_workstation_lab/experiments/APV2SERVE0/server_config.json` before worker capture. No source/model/task data outside the lab was edited for APV2SERVE0. The lab receipt binds the copied config SHA and live worker argv. Historical Q0S2's saved config remains under its own experiment directory.
