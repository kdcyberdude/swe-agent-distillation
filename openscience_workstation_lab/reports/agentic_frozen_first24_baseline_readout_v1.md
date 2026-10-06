# Agentic-27B frozen first-24 historical baseline

Read-only aggregation on 2026-09-29 from the first 24 IDs in `cohorts_v1.json` (SHA-256 `799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9`) and its 24 frozen `benchmarks/results/agentic-27b/mini-swe-agent/<id>/result.json` files. Each saved result is `status=complete`; the cohort file pins the individual result hashes. All 24 record local model revision `2173ae2effcf4237ac75bb802ad150fba2e447f2`, mini-SWE-agent harness revision `04d809ceab9df28f9adaed044884180159172930`, grader `2026-09-25-dependency-era-v5`, configured context 262,144, and `sampling=null` (server default was not expanded in these result records).

| Measure | Saved first-24 aggregation |
| --- | ---: |
| Externally verified resolutions | 17 / 24 (70.83% single saved attempt) |
| Verified task failures | 7 / 24 |
| Model calls with usage | 1,025 |
| Sum of episode elapsed times | 51,243.567 s |
| Shortest / longest episode elapsed | 235.576 / 6,939.853 s |
| Sum of prompt / completion tokens | 25,318,491 / 1,171,540 |

The seven failed IDs are `rich_3676`, `rich_3535`, `fastapi_14791`, `rich_3061`, `fastapi_14583`, `fastapi_15023`, and `fastapi_14512`. The separate frozen 48-task cohort contains 12 failures and is the basis of the planned 20-attempt FP8 repeat study; it must not be conflated with these seven first-24 failures.

The elapsed sum adds per-episode durations; it is **not** measured campaign wall time or GPU time because historical episodes may have overlapped. This is a historical BF16 checkpoint reference, not a matched controlled FP8 comparison or a new solve-rate measurement. A future comparison must freeze the same 24 IDs, reset/verifier, harness, generation limits, sampler, and evaluate uncertainty by incident rather than counting calls as independent tasks. The shortest episode, `fastapi_14492`, is preselected only for the first FP8 integration smoke by minimum saved elapsed time across all 24 regardless of outcome; its single result must not stand in for first-24 accuracy.
