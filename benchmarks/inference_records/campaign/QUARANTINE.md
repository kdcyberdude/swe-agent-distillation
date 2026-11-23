# WARNING: do not build datasets from these traces as they are

**Read this before using any episode in this directory for training data, skills, or score claims.**

These are the Inkling-2-Mini rollouts of the 129 public tasks (rollouts 1–8, November 2026). They were run before
the installed-library block existed. More than half of the episodes are not valid evidence:

| Problem | Episodes | What it means |
| --- | --- | --- |
| Installed-library shortcut | 83 (42 tasks) | The agent read, or its Python imported, a newer released copy of the task's own library from outside `/workspace` (site-packages, dist-packages, pip's vendored copy, the wheel folder). Those copies already contain the fix. The official prompt forbids this, and the hidden test repositories are private, so the trick teaches a habit that cannot work there. |
| Ungradable task | 275 (55 tasks) | The reference fix itself fails the official-like grader, so "unresolved" proves nothing. |
| Free-pass task | 20 (5 tasks) | The tests pass with no fix at all, so "resolved" proves nothing. |

Counts are for rollouts 1–7 as of 2026-11-23 (622 episodes, 294 trusted). Rebuild after more rollouts land.

## Rules

1. Use only episodes with `"trusted": true` in [quarantine.json](quarantine.json). Nothing else.
2. A task counts as solved only through a trusted episode: **44 tasks**, not the raw 55.
3. Treat these tasks as **not yet inferred** — they need fresh runs with the block on:
   - `solve_withdrawn` (solved only through the shortcut): `rich_3471`, `rich_3675`, `rich_3938`, `rich_3942`, `rich_3953`
   - `not_validly_attempted` (every episode used the shortcut): `rich_3063`
4. Preferred: do not use this campaign for a dataset at all. Generate new traces with
   `inkling_rollouts.py --cloak-task-libraries`, which makes the copies unreadable to the agent, then run the
   detector on the new traces and expect zero `installed_library_*` flags.

## Rebuild the manifest

```sh
python3 benchmarks/official_adk/trace_quarantine.py \
  /alex/gemma_swe_artifacts/inkling_rollouts/campaign/progress.jsonl \
  benchmarks/inference_records/campaign/quarantine.json \
  --ungradable /alex/gemma_swe_artifacts/solvability_20261122/reference_fails_official_ids.json \
  --free-pass /alex/gemma_swe_artifacts/solvability_20261122/free_pass_measured_ids.json
```

The two ID lists were measured in the official-like image: the reference fix was graded on all 129 tasks (55 fail),
and an empty patch was graded on the 74 that remain (5 pass).

The trace files themselves are kept unchanged as evidence. This file and the manifest only say which ones to trust.
