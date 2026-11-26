# External tasks in a running OPD training

**What to merge.** The changes are on branch `worktree-agent-aeba6241ae3f8efb4`.
- Take `benchmarks/opd/external.py` and the whole of `benchmarks/opd/task_env/` from the branch as they are. Neither exists in the main checkout.
- Port `run.py` by hand. The main checkout's `run.py` is untracked and has moved on (`create` mode, `run.lock`, TensorBoard, `--keep-minutes`, eval, pool reload with the exit-75 cloak restart). A 3-way merge against the version imported in `98d2dc78908` leaves 4 conflicts.
- A resolved file and its patch are ready: `/alex/gemma_swe_artifacts/opd_tasks_20261125/merge/run.py` and `run.py.patch`. The patch is against the main-checkout file with sha256 prefix `3fad2253fd52`. Review it before use.

Conflict notes:
1. **Sampler setup:** take the branch block (`check_order`, `refresh_pool`, `GrowingSampler`). Keep `fresh=fresh` in `launch.update`.
2. **`collect()`:** keep the owner's pool reload and the cloak/`unhidden` check. That check must stay on the base pool only: external tasks run in their own actors, and counting them would trigger an exit-75 restart for every new repository. After `serve(policy)`, run `refresh_pool()`, then `pool = training_pool()`, then `manifest(..., external)`.
3. **Other branch hunks:**
   - the `DEFAULTS` keys;
   - the imports;
   - the `ExternalTasks` setup and the `task_env` copy into `sources/`;
   - the external route in `attempt()`;
   - the image `prefetch()` thread;
   - `replace()` (runtime skip);
   - the `task_env` hashes in `launch`.
4. `base_pool` is read once at startup. A base-pool task added to the pool file later joins only if the order file lists it.

**Start command** (from the repository root; set NAME):
```sh
benchmarks/.venv/bin/python benchmarks/opd/run.py start --run /alex/gemma_swe_artifacts/opd/NAME \
  --learner-gpu GPU-1738707b-dfa6-96df-839a-a291d4272011 --rollout-gpu GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 \
  --pool /alex/gemma_swe_artifacts/opd_tasks_20261125/pool_110.json --include-held-out 1 \
  --task-source /alex/gemma_swe_artifacts/opd_tasks_20261125/env/tasks \
  --task-status /alex/gemma_swe_artifacts/opd_tasks_20261125/env/status.jsonl \
  --train-order /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/train_order.jsonl --grow 1 \
  --cpu-start 0 --cpu-count 24
```
- `pool_110.json` holds the 57 `optimize` and 53 `held_out` tasks of `prompt_split.json`.
- With these two flags removed (`--pool`, `--include-held-out 1`), only the 57 optimize tasks train and the held-out ones are skipped by name in `skipped.jsonl`.
- Resume with `run.py resume --run /alex/gemma_swe_artifacts/opd/NAME`; `--grow` and the paths are saved in the run's `config.json`.
- Optional: `--task-cpus 2 --task-memory-gib 8 --image-floor-gib 250`.

**How tasks get added.**
- The validator checks each task on its official environment only: published images as published, OpenSWE Dockerfiles built unmodified. A task that fails a check is skipped with its reason.
- After every 25 finished tasks, `task_env/grow_order.py` orders all ok tasks with `v2/order.py`. It appends the new ones to `train_order.jsonl` as whole lines in a single append and never rewrites earlier lines.
- Status rows, `tasks.jsonl`, snapshots and archives are append-only or written with a rename. A task's row says ok only after its image archive is complete.
- Before each group is drawn, `run.py --grow` re-reads the status file, the task rows, the archive index and the order. It only re-reads when a file's mtime or size changed, and it reads whole lines only.
- Newly ok tasks are drawn first, in file order. When every usable task has been served, a new round over all of them starts.
- A task whose newest status row is not ok is dropped.
- Delay: up to 25 validations plus one wave.
- The sampler state (`kind: grow`) is saved with every group, so a resume continues the same round.

**Environment failure mid-training.** If an image load, container start or actor fails:
- the task is skipped for the rest of the run (`skipped.jsonl`, `stage: runtime`) with a WARNING;
- it is replaced at once by the next task under the same rule;
- saved sampler states are patched to match.

**Disk and CPU.**
- Images load from the `/alex` archives, never from a registry. A load needs `/` free above `--image-floor-gib`, and images the run loaded are evicted again.
- The validator uses CPUs 0–47 at nice 19 with `--cpu-shares 2`, under `--lent-cpus 0-23`. CPUs 0–23 go to the training while any `opd-actors-*`, `opd-student*`, `inkling-actors-*` or `e4b-eval-*` container runs, so keep the training on `--cpu-start 0 --cpu-count 24`.
- The validator keeps `/` at 250 GB or more free and `/alex` at 200 GB or more. It stops starting relevance-C tasks when `/alex` is within 60 GB of that floor (logged in `env/progress.log`).

**Counts.**
- The `{"preflight": {..., "added": N, "dropped": M}}` lines in the run log.
- `env/progress.log`, written every 30 minutes.
- On demand:
  ```
  python3 -c "import sys; sys.path.insert(0, '/alex/gemma_swe_artifacts/opd_tasks_20261125/env/task_env_current'); from common import latest_status as l; s = l(); print(sum(r['ok'] for r in s.values()), 'ok of', len(s))"
  ```

**Validator (unattended).**
- It runs as systemd --user units that start at boot (linger is on) and resume on their own (2026-11-26, after two reboots):
  - `gemma-swe-taskenv-validate.service`: the validator with the arguments in `README.md` plus `--after-batch 'python3 -I benchmarks/opd/task_env/grow_order.py'`, `--retry`, nice 19, `CUDA_VISIBLE_DEVICES=`; it waits for `docker info`, and on stop the whole cgroup ends and its own `opdtaskenv-*` check containers are killed. Unrecorded checks are redone on start; ids taken from `recheck.txt` are logged in `env/recheck_queued.jsonl` and queued again on start until a status row records them; NUL bytes or a torn last line left by a power cut are dropped first (`env/repaired.jsonl`, bytes in `<file>.torn`). `Restart=on-failure`; it exits 0 when its queue is empty;
  - `gemma-swe-taskenv-janitor.service`: `task_env/janitor.py`;
  - `gemma-swe-taskenv-curriculum.timer`: runs `gemma-swe-taskenv-curriculum.service` (`python3 -I v2/scripts/curriculum.py`, log `v2/curriculum.log`) 5 min after boot and every 30 min;
  - source: `env/validator_src/current` -> the snapshot (`git archive <sha> benchmarks/opd benchmarks/official_adk` into `env/validator_src/<sha>/src`); `env/task_env_current` points through it. Unit files: `benchmarks/systemd/gemma-swe-taskenv-*`, installed as copies in `~/.config/systemd/user/`;
  - logs: `env/validate_service.log`, `env/janitor.log`; progress every 30 minutes in `env/progress.log`; per-task results in `status.jsonl`.
- **Status / stop / disable:** `systemctl --user status gemma-swe-taskenv-validate`; `systemctl --user stop gemma-swe-taskenv-validate gemma-swe-taskenv-janitor gemma-swe-taskenv-curriculum.timer`; `systemctl --user disable --now ...` (same names) to keep them off after a reboot. New code: extract a new snapshot, repoint `env/validator_src/current`, then `systemctl --user restart gemma-swe-taskenv-validate`. New candidate ids: append to `candidates.jsonl`, build their rows, restart the unit, then append them to `recheck.txt`.
- **Two graders (owner, 2026-11-26):** a status row is ok with `grader: competition` (passes the competition verifier) or `grader: dataset` (fails it but passes the dataset's own check from `tasks/grader/dataset.jsonl`); `test_cmd` records the command. Run 18 rechecked 272 of the 721 earlier class-(c) skips before the reboot; the rest were re-appended to `recheck.txt` at each restart (374 for run 20; ids appended before a start are not read by that run).
- **Easy SWE-rebench slice (owner, 2026-11-26):** `v2/scripts/add_easy_rebench.py` appended 572 candidates (`selection: easy_rebench_20261126`; 1 file, ≤10 changed lines, ≤3 FAIL_TO_PASS, published image, OpenHands solve rate ≥0.8) after select_v2's own admission filters. Their task rows came from `build_rows.py --pool` and `--dataset-grader`, and they were queued first via `recheck.txt`. New candidate ids need a validator restart (candidates and task rows are read at start).
- **After a crash/reboot:** appended JSONL files can end in NUL bytes (2026-11-26: `bandwidth.jsonl`, `pulled.jsonl`, then `images/index.jsonl` with no row lost; originals kept as `*.pre_reboot*_nul_20261126`). The validator now repairs these itself at start.
- **Archive spill to / (owner, 2026-11-26):** when `env/spill_enabled` exists and /alex is below `--alex-floor-gib`, new archives go to `/home/kd/opd_env_images` on / (manifest there, real path in `images/index.jsonl`; each new layer there with a symlink in `images/layers`), and every relevance tier is admitted. Work pauses only when / is below `--floor-gib` (both disks at floors: noted in `progress.log`). Training must read layers with the `common.load` from this commit or later (zstd is fed on stdin; older code runs `zstd -dc <path>`, which ignores symlinks), so create `env/spill_enabled` only after main has that `load`.
- It exits when the queue is empty. Infrastructure failures retry 3 times with backoff, plus 3 requeue rounds per run. A later restart with `--retry` (command in `README.md`, plus `--after-batch 'python3 -I benchmarks/opd/task_env/grow_order.py'`) retries only those.
- **OpenSWE:** these rows carry no FAIL_TO_PASS/PASS_TO_PASS lists. The official verifier decides on whole test files: the reference fix must pass them and the empty patch must fail.

**Stub test** (`pipeline_test.py --grow`, CPU only):
- The order started with 2 pool tasks. `mkdocs_click_29` was appended to the order and status files after group 0.
- It was served first in group 1, in its own actor from the archive, and graded.
- Its status then turned not-ok and it was dropped on resume. Group 2 continued the saved round.
- 3 updates in total. `PIPELINE_GROW_TEST_PASSED` (2026-11-25, run `/alex/gemma_swe_artifacts/opd/pipeline-grow-20261126T012404`).

**Known limits.**
- Docker Hub allows 100 anonymous pulls per hour. Pulls wait it out while builds continue.
- OpenSWE builds take minutes each, and Dockerfiles that use Alibaba's internal mirror fail as published.
- An installed copy of the task's own package is only detected, never cleaned, so those tasks are skipped. This covers packages that pip vendors, such as `urllib3`, `rich` and `packaging`.
- Tasks admitted earlier with a cleaned copy (`sanitized` in their row) are still cleaned by their actors.
- The 110 original pool tasks are unchanged.
