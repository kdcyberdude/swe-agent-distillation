# 32768-input / 32768-output capacity request v1 independent review

**Decision: REJECTED; do not launch this frozen candidate.** One P1 startup defect was reproduced. This review made no HTTP, GPU, systemd or Docker call.

| Severity | Location (file:line) | Finding |
| --- | --- | --- |
| P1 | `adapters/resum32k_input_output_probe_v1.py:86` | The worker checks its own shared lease once before the actual scheduler has committed it. Normal systemd start-before-lease ordering can abort this one-shot capacity request before HTTP. |

## Exact bytes and reproduction

The candidate SHA256 is `1281bb57e2cff0535488d6ce9fa27c15358aba7d587d431b050a67acaa2e0607`. All 15 pinned live sources/input/receipt files and their frozen candidate archives match. Two focused parser tests covering seven mutations and the planned benchmark-Python dry run pass; these checks do not exercise startup ordering.

The independent CPU reproduction calls the actual shared `lease_run.launch` producer and the actual request `run`, substituting synthetic systemd, shared-state and HTTP operations inside a temporary root. On its systemd start callback, the original unit is synthetically live while active_lab_jobs is still empty. The worker immediately raises `Original request lease differs`; the producer then commits the correct own lease. [Raw trace](../experiments/RESUM32KINPUTOUTPUT1_INDEPENDENT_CPU_REVIEW1/lease_startup_race_repro_v2.stdout) and [machine decision](resum32k_input_output_probe_v1_independent_prelaunch_review_v1.json) are retained. The initial independent fixture incorrectly marked the already running service inactive; that fixture-only failure and source remain preserved, and the separate corrected reproduction passes. Candidate implementation and archive were not edited.

A new version needs a bounded handshake awaiting both original launch receipt and shared lease while checking exact own PID/invocation/cgroup/start identity, and must reject identity turnover or inconsistent lease/receipt fields before HTTP. Review that new frozen package separately.

## Other inspected boundaries

Installed vLLM completion protocol/serving sources support return_token_ids, first-chunk prompt IDs, generated delta IDs, final usage, min_tokens and ignore_eos. The request's forced-length contract requires actual 32768 prompt IDs to equal the frozen input, 32768 generated IDs, usage32768/32768/65536 and length termination. The proposed zero-GPU/zero-Docker helper reserves one CPU and4 GiB under3900+90 seconds; its service-lifetime check requires3990 seconds remaining. The stable selected-resident/promotion/source admission and periodic original service checks were read, but no live check was invoked in review.

A prior saved4090 request with32768 input and1 output completed in6.863 seconds; the1024-output variant took28.818 seconds. Those files do not demonstrate a current prefill exceeding60 seconds. A longer bounded read timeout may be a sensible policy for current cold/contended work; it is not a measured requirement established here. Keep the3600-second stream and3900+90-second unit bounds independent of that setting.

No combined maximum serving result, quality, behavior-score density, K6 or training qualification is established by this rejected CPU package.
