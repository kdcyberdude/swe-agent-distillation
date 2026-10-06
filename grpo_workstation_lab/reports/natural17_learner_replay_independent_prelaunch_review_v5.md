# NATURAL17LEARNERREPLAY5 independent CPU prelaunch review

**Decision: BLOCK the V5 six-GPU launch.** The frozen V5 monitor cannot establish ownership from the `launch.json` that the frozen lease launcher actually writes. A normal successful launch would start the leased learner, but the monitor would reject its launch receipt before saving ownership. No GPU, Docker container, systemd unit, model inference, or optimizer job was launched for this review. I changed only this report.

## Exact-byte and CPU evidence

I read the root and lab `AGENTS.md`, lab `GOAL.md`, `STATUS.md`, `PLAN.md`, the V4 independent BLOCK review, V5 candidate report, adapter, wrapper, monitor, tests, manifest, controls, inherited scorer and lease launcher. Independent SHA-256 recomputation matched **10/10 NATURAL17 capture pins**, **7/7 code pins**, **10/10 source/model metadata pins**, and **4/4 external-control pins** in the [manifest](../experiments/NATURAL17LEARNERREPLAY5/manifest.json) and [controls](../experiments/NATURAL17LEARNERREPLAY5/external_controls_plan.json). A fresh `sha256sum models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors` over the 23,265,352,448-byte weight file yielded the manifest's full-base digest `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`. The capture validates 1,302 prompt IDs, 183 generated IDs ending in token 50, equal finite raw/sampling serving scores, and action positions 1302–1484.

The exact frozen hashes are: adapter `29191e1ed93cdcd0cb39298d4a8a6cbc612dbc0b3ab051d580c3060008f72866`; wrapper `99f72e764d441ef374cfb2976c8f5c1a9f2bafdcbdbdaefadd15624afa0aa060`; monitor `e003b23a193189a667f6b2320af5d58fc3597bd56b33375d7f00644b923d82f4`; tests `185d715ed4e63f5a7482ffa6dc024a45f1deb8a6bbe534410b32f978680ff3f2`; manifest `cf6140e25e74c72bfb75f7feab41ab716b3b110809b5a93f9b227869e28e3a54`; controls `7cf32eb12bc42544f2054d0ca95463500b33f9e3c1fd870c48913ecea5dc8ab7`.

With `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''`, `benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_learner_replay_v5 -q` returned **25 tests, OK**. The adapter `--dry-run` returned manifest hash `cf6140...e28e3a54`, 1,302/183 tokens, terminal 50 and `optimizer_step=false`; the `/usr/bin/python3` monitor `--dry-run` returned the same manifest hash. Independent terminal fixture injections accepted successful A→blank, and rejected A→B→blank, a missing/rotated journal start, a mismatched start cursor, missing start and exit receipts, substituted B exit, failed A exit or systemd row, blank terminal with nonzero MainPID, forged parity, missing midpoint suffix and a forged `optimizer_step=true`. These fixture outcomes test monitor branches, not the real launch receipt producer.

Read-only `systemctl --user show grpo-lab-learnersuffixv2.service` on this host returned inactive/success/exit 0, MainPID 0, empty cgroup and blank `InvocationID`. `journalctl --user -u grpo-lab-learnersuffixv2.service -o json --no-pager` returned one manager `Started grpo-lab-learnersuffixv2.service ...` record with `MESSAGE_ID=39f53479d3a045ac8e11786248231fbf`, `USER_UNIT=grpo-lab-learnersuffixv2.service` and a nonempty `__CURSOR`. Thus V5's [journal filter](../orchestration/natural17_learner_replay_monitor_v5.py) matches the observed host event form. This is a prior unit, not a live V5 journal test; absent or rotated V5 history rejects terminal proof.

## Blocking launch receipt mismatch

The frozen [lease launcher](../orchestration/lease_run.py) `snapshot_code()` takes the first `.py` in `manifest["command"]` as its entry, then archives only that script's direct local imports. V5's first `.py` is [the exec wrapper](../orchestration/natural17_learner_replay_exec_v5.py), which imports only standard-library modules. The learner adapter is referenced only by `manifest["learner_command"]` and is not discovered by this snapshot. `lease_run.launch()` writes the resulting dictionary verbatim into `launch.json["source_sha256"]`.

I called `snapshot_code(manifest_path, manifest_bytes, manifest["command"], temporary_artifact)` with the exact V5 manifest and no launcher or service. Its complete key set was only:

```text
grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY5/manifest.json
grpo_workstation_lab/orchestration/natural17_learner_replay_exec_v5.py
```

The [V5 monitor](../orchestration/natural17_learner_replay_monitor_v5.py) `returned_owner()` instead requires `launch.json["source_sha256"]["grpo_workstation_lab/adapters/natural17_learner_replay_v5.py"]` to equal the manifest pin. Removing this fabricated adapter entry from its own otherwise passing fixture reproduces `RuntimeError: Returned launcher or outer lease identity unresolved`. The [test fixture](../tests/test_natural17_learner_replay_v5.py) supplies that adapter key by hand, so all 25 tests miss the producer/consumer mismatch. Since `returned_owner()` runs before `save_owner()`, the monitor cannot safely own or stop a normal launched V5 unit. This is a deterministic integration failure, independent of the terminal A→blank repair.

## Wrapper and scope

The wrapper writes a create-only, fsynced start receipt before `subprocess.run()` and a create-only exit receipt only after it returns. CPU injection of a nonexistent child executable produced `FileNotFoundError`, left `main_start.json`, and produced no `main_exit.json`. That path fails closed at the terminal proof, but the wrapper has no cleanup receipt or recovery action for a spawn exception. The parent must reconcile any successful lease whose monitor cannot bind before attempting a new ID. No live wrapper cleanup behavior was tested.

Repair the V5 producer/consumer contract in a new frozen one-shot candidate and add a CPU test that uses the actual `snapshot_code()` output to build the launch fixture. The adapter must still be independently pinned at execution and at monitor admission; do not invent a `launch.json` key the launcher cannot produce. Re-review the new exact bytes and obtain fresh parent resource admission before the bounded no-update replay. A passing short replay would qualify only first-action parity, not a K=6 task group, optimizer step, resume, compaction, or the 32,768-input plus 32,768-output call.
