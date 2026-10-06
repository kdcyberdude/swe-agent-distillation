# AGENTICFP8CHANNEL2 independent CPU prelaunch review

**Decision: PASS for one bounded protocol probe only.** `APPROVED_AGENTICFP8CHANNEL2` is the review marker for the candidate's admission gate. This is approval of the reviewed command and resource envelope, not evidence that a 75,000-token request, full 262,144-token context, SRE task, or training run works. Parent orchestration must still reconcile live leases/processes, verify the selected GPU UUIDs and resource headroom immediately before launch, make the manifest's prescribed admission/review-only change, and retain its sole authority over the lease and systemd unit.

## Exact bytes and checks

| Reviewed file | SHA-256 |
| --- | --- |
| `adapters/agentic_fp8_channel_protocol_v1.py` | `cd9c964ad51cf468b2f5150743fb15d5a99c8b061606081d17d3f3a734b01f93` |
| `experiments/AGENTICFP8CHANNEL2/manifest.json` (pending state) | `f4756e788fb1113637e268d48194642a59e19d61789001e05be60f58bae2c2ff` |
| `tests/test_agentic_fp8_channel_protocol_v1.py` | `edda3354c8a95d4e5d6daa92a6c6bbfe261f45ca1f665270a82fa4b5eeba1792` |
| `reports/agentic_fp8_channel2_protocol_candidate_v1.md` | `dfdcef7eba6ec38c82ffb79112cee0fd358a1e6a0b0bb9b7468c3e7c5a180377` |
| Shared `grpo_workstation_lab/orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` |

From project root, independently ran `benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_channel_protocol_v1 -v`: **8 passed**. Ran `benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_channel_protocol_v1.py --dry-run`: passed, reporting 75,617 raw content tokens, the exact server argv, request plan, and source pins. Neither command started a model, GPU job, Docker container, or service. The wrapper checks the frozen first-24 baseline hashes and verifies their peak as 74,890 prompt tokens on `httpx_3672`. It checks model revision, architecture, index/shard metadata, tokenizer/chat template, installed vLLM loader, online FP8, chat protocol/serving sources, imported v1 helper, and shared lease source. Full weight shard bytes are not rehashed at admission.

## Contract and controls

- The server argv uses the existing local Agentic-27B checkpoint, online `fp8_per_channel`, pipeline degree 3 on physical 4090s 2/3/4, `--max-model-len 262144`, one sequence, port 8032, and the previously qualified reasoning/tool parsers. This is a configured maximum, not a measured 262,144-token result.
- The final-answer case requires one nonempty assistant message and `finish_reason=stop`. The forced named `noop` case requires `finish_reason=stop`, exactly one call, a nonempty call ID, function type/name, and JSON `{}` arguments. The installed pinned vLLM serving source explicitly assigns `stop` to a **named** tool choice; the old `tool_calls` expectation was corrected and has negative tests. These probes check protocol shape, not answer quality or execution of a real tool.
- The deterministic long case builds 75,617 raw tokenizer tokens. Success requires **observed server** `usage.prompt_tokens >= 75000` and at least one completion token. It retains prompt hash/count and response/usage; the long response is capped at 16 generated tokens. The observed server count remains unknown until execution.
- Admission pins 21 GiB estimated peak plus 2 GiB per-card reserve, 8 CPU threads, 64 GiB estimated plus 32 GiB host RAM reserve, at least 100 GiB disk free, 2 GiB output quota, zero Docker slots, exclusive GPU UUIDs and port, and zero cgroup swap. The monitor samples selected GPU free memory, worker processes, host memory, owned-unit swap and recent OOM log text every two seconds and terminates its own process group on a fault. The 75k prefill can still exceed the estimate; that is a bounded exploratory OOM risk, not evidence of safe 75k capacity.
- The internal target is 840 seconds. Individual HTTP calls have hard `SIGALRM` wall deadlines (at most 120/120/600 seconds and bounded by remaining internal time); readiness is bounded at 300 seconds. Shared lease construction applies `RuntimeMaxSec=900`, `TimeoutStopSec=20`, `MemorySwapMax=0`, cgroup kill mode, and no restart. The manifest's 930 seconds per 4090 (2,790 4090 GPU-seconds total) is a reservation including a 10-second reconciliation margin; actual usage is unmeasured. The unit cap and stop drain are the final bounds if incidental work overruns the nominal 840-second target.
- The wrapper creates a single-use source snapshot and running receipt, saves each case, and writes a terminal receipt. It now attempts process-group TERM/KILL and joins the monitor even if its first receipt write fails; a CPU regression test covers this. Persistent disk failure or hard system kill could still prevent a final JSON receipt, so unit journal, lease state, and parent reconciliation remain necessary terminal evidence. It never permits an automatic retry under the same experiment ID.

## Live success and limits

Call this probe successful only if the parent records the approved exact command/lease, terminal unit and cgroup state, zero swap and reserve evidence, a `protocol_pass` receipt with final, named-tool and observed >=75k long cases, server cleanup, and reconciled lease. Report failed cases and OOMs as outcomes. This probe cannot establish 262,144-token serving, SRE task success, 32K-input plus 32K-output GRPO, or training correctness. It consumes no Docker environment and should not be interpreted as an OpenScience agent evaluation.
