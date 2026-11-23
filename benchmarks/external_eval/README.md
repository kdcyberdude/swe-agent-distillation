# External evaluation set builder

Builds a repository-disjoint evaluation set in the official `data/tasks.jsonl` + `snapshots/<id>.tgz`
layout, matched to the 110-task training pool's shape. It produces no task data in Git. The set is
written to `/alex/gemma_swe_artifacts/external_eval_<date>/`, and its `README.md` records the
results.

Pipeline (run from this directory, `$R=/alex/gemma_swe_artifacts/external_eval_20261123`,
`$PY=$R/work/venv/bin/python` (pyarrow ≥ 20)):

1. `python3 profile_pool.py --tasks <repo>/data/tasks.jsonl --ids .../pool_ids.json --out $R/profile.json`
   computes training-pool shape metrics. Counts only, from `metrics.py`.
2. `python3 download_sources.py --out $R/sources` downloads revision-pinned HF shards (SWE-rebench, -V2,
   -leaderboard, SWE-bench-extra, SWE-Gym) with SHA-256 checksums.
3. `python3 sft_exposure.py ...` lists repos and tasks already used for local SFT; those are excluded.
4. `$PY catalog.py --root $R` merges the Python candidates and excludes fastapi/rich/requests/httpx and
   their relatives, SFT-exposed repos, docs-only patches, and non-Python code changes. It drops docs
   and changelog hunks from the reference patch (the training patches carry code only).
5. `python3 fetch_prs.py --root $R --repos ...` fetches the PR title and body through `gh`. The problem
   statement is `title\n\nbody`, like the training pool.
6. `python3 build_image.py --out $R/image --tag gemma-swe-external-eval:<date>` builds wheels for the
   requirements in `deps.json` in a networked helper. It then runs an offline `docker build` over
   `gemma-swe-adk-perf:0.30.0-split-v1` and checks that no pre-existing package changed. It also
   installs the src-layout import hook (`external_eval_hook.py`, the same rule as the training image).
7. `$PY build_stage.py --root $R --batch <name> --repos ... --n N --cap C` builds a profile-matched
   sample (`select_tasks.py`) and snapshots: HEAD at the base commit, `main` only, ancestry only.
8. `./run_grade.sh <image> $R/stage $R/stage/batches/<batch>.json $R/grading/<run> reference noop` runs
   the official `verify_task` with the subprocess sandbox on the `train-blackhole` network.
9. `$PY check_snapshots.py --root $R/stage --ids ... --out $R/stage/snapshot_audit.json`, then
   `$PY finalize.py --root $R --runs <final-image runs> --n 80 --cap 8`, admits tasks and writes the
   release files.

Rules: never install a release of an evaluated repository into the image. Never mount `stage/` or the
release `tasks.jsonl` into an acting model's sandbox; it holds reference and test patches, like
`data/tasks.jsonl`. Label every container `external_eval=1`.
