# Controlled4090 fixed comparison assessment

Status: sealed_all18_fixed_cells; 18/18 terminal. Original ten-hour deadline missed.

| Task | Role | append262k | recent32k | summary32k |
|---|---|---:|---:|---:|
| #3 rich_3043 | train | resolved | resolved | resolved |
| #4 fastapi_14873 | train | resolved | resolved | resolved |
| #8 requests_7505 | train | resolved | resolved | resolved |
| #19 rich_4070 | train | unresolved | unresolved | unresolved |
| #30 fastapi_14459 | validation | resolved | unresolved | unresolved |
| #2 rich_3676 | train | resolved | resolved | resolved |

| Arm | Resolved / planned | Episode minutes | HTTP prompt tokens including compactor | HTTP output tokens including compactor | Compactions |
|---|---:|---:|---:|---:|---:|
| append262k | 5/6 | 89.26 | 4,566,312 | 146,071 | 0 |
| recent32k | 4/6 | 84.17 | 3,907,501 | 140,675 | 0 |
| summary32k | 4/6 | 79.84 | 3,357,036 | 138,233 | 4 |

## Interpretation

These are descriptive outcomes of six fixed development tasks. No unseen-test, population or learning gain is established. Summary costs include every captured compactor request. Unresolved, timeout and error cells remain in the denominator.

## Limits

- One fixed seed per task; six historically exposed tasks, including one validation task.
- 18 cells are not18 independent tasks. Five tasks are current TRAIN, one current VALIDATION; none is unseen TEST.
- Same original three4090 actor and configuration, reset identities and rotated arm order remove major hardware/load/reset confounds.
- Arm execution is sequential; host co-load, timing variation and divergent sampled trajectories remain.
- Observed pre-mechanism prompt variation: #3 call10 grep stdout/stderr ordering; #4 call24 Python function-address strings. No source normalization was applied.
- Seed42 does not couple random draws once prompts diverge. Uncompacted summary arms provide no summary mechanism evidence.
- append262k is a research baseline and does not satisfy the competition32k ceiling.
- Actual HTTP token counts prove observed requests; allocated KV capacity is not a full262k request qualification.
- Controlled summaries use6000-character bounded tool observations, unlike the separate native TRAIN fullAPI projection.
- Raw model logprobs at temperature.6/topP.95 are not neutral behavior sampling density.
- Episode/controller seconds and token counts are measured; no GPU energy, money or campaign duty-cycle estimate is inferred.
- This prespecified nonrandom development sample cannot support a population confidence interval or causal learning gain.

## #19 controlled summary factual checks

- Both label edited files Attempted/Unverified and retain syntax/test verification as pending.
- Broken multiline method signatures and heredoc expansion diagnostic remain in summaries.
- Second summary correctly records git checkout reset and executed modify_console_v2.py with syntax still unverified.
- First summary is immediately superseded through a second compactor; only second summary reaches next agent HTTP35.
- First summary calls whole heredoc edit failed although raw source27 has exit0 plus command-not-found; that only establishes a diagnostic.
- Source57 still uses inspect.stack after attempted removal of import inspect; this specific consistency risk is omitted.
- 6000-character tool clipping prevents an all-source-facts retention claim.
- Neither summary asserts verified tests or successful completed repair, but absence of these sampled overclaims is not full fidelity qualification.

## Evidence

Machine-readable assessment: [controlled_resum_4090_completed_panels_independent_CPU_assessment_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/controlled_resum_4090_completed_panels_independent_CPU_assessment_v1.json). Source SHA256 pins and exact HTTP/source joins are included there.
Recompute on CPU: `/usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/controlled_resum_4090_completed_panels_independent_CPU_reader_v1.py --final --write-reports` (outputs are create-only).
