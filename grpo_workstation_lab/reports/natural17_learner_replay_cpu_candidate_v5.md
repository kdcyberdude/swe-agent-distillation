# NATURAL17LEARNERREPLAY5 terminal identity repair

**CPU candidate pending independent exact-byte prelaunch review.** No GPU, Docker, systemd unit, model, task episode, or optimizer job was launched by this work. V1–V4 and the frozen NATURAL17 capture remain unchanged.

The [V4 review](natural17_learner_replay_independent_prelaunch_review_v4.md) found that this host clears `InvocationID`, `ExecMainPID`, and main start/exit timestamps after successful transient units unload. Read-only `systemctl --user show` of the prior successful `grpo-lab-learnersuffixv2.service` showed inactive/success/exit 0, MainPID 0, empty cgroup, and blank InvocationID. Its user journal still exposed exactly one manager `Started` event with a durable `__CURSOR` and message ID `39f53479d3a045ac8e11786248231fbf`. A query scoped to the current boot returned no historical event after the reboot, so V5 reads the unique one-shot unit's full journal history.

V5's [main-process wrapper](../orchestration/natural17_learner_replay_exec_v5.py) runs the unchanged six-rank no-update torchrun command and saves create-only, fsynced start and normal-exit receipts. They bind the systemd `INVOCATION_ID`, main PID, `/proc` start ticks and cgroup, monotonic timing, and child return code. The [monitor](../orchestration/natural17_learner_replay_monitor_v5.py) binds returned launcher A and the parent's lease to the live A/PID/cgroup, original start receipt and sole manager-start journal cursor before saving ownership. It waits at most 4.75 seconds for those startup proofs while rechecking live A. At terminal, a blank InvocationID is accepted only if the original A exit receipt reports code zero, the main PID with original start ticks and its cgroup have no live members, the systemd row is inactive/success/exit zero with MainPID 0 and empty cgroup, and the journal still contains the same sole manager start cursor. A same-name B start adds a second cursor and is rejected even if B has also ended before the next poll. Missing journal/receipt evidence fails closed. Named stop still requires the exact active A/PID/cgroup checks before and after a durable stop intent.

The numerical path is unchanged from V4: for each of six hash-linked rank reports, recompute all 183 learner-versus-frozen serving scores under mean absolute ≤0.02 nat and maximum ≤0.10 nat, check the four fixed suffix records, and require all rank/summary/no-update flags to agree. The local packed Gemma QAT checkpoint, rank-32 q/v LoRA, math-SDPA/root-FSDP replay, six pinned GPU UUIDs, 1,302 prompt tokens and 183 generated tokens remain frozen. This is a **no-update first-action parity screen**; it does not qualify an SRE episode, K=6 reward group, optimizer step, resume, compaction, nonzero adapter, or the 32,768-input plus 32,768-output case.

CPU verification with CUDA hidden:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_learner_replay_v5 -q
# Ran 25 tests — OK
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/natural17_learner_replay_v5.py --output-dir /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY5 --dry-run
# exit 0: 1302 prompt / 183 generated / terminal token 50 / no update
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/natural17_learner_replay_monitor_v5.py --dry-run
# exit 0: exact manifest SHA-256 cf6140e25e74c72bfb75f7feab41ab716b3b110809b5a93f9b227869e28e3a54
```

The new CPU cases accept successful A→blank, reject A→B→blank, missing A exit, B's substituted exit, failed A exit, and a still-live original PID/cgroup. The inherited cases reject forged parity and missing suffix records, failed terminal rows with prewritten passing files, current B during ownership/stop, source drift, altered capture tokens, and log truncation/missing-log states. The wrapper's create-only receipt test runs `/bin/true` without a model or service.

| Frozen V5 file | SHA-256 |
| --- | --- |
| `adapters/natural17_learner_replay_v5.py` | `29191e1ed93cdcd0cb39298d4a8a6cbc612dbc0b3ab051d580c3060008f72866` |
| `orchestration/natural17_learner_replay_exec_v5.py` | `99f72e764d441ef374cfb2976c8f5c1a9f2bafdcbdbdaefadd15624afa0aa060` |
| `orchestration/natural17_learner_replay_monitor_v5.py` | `e003b23a193189a667f6b2320af5d58fc3597bd56b33375d7f00644b923d82f4` |
| `tests/test_natural17_learner_replay_v5.py` | `185d715ed4e63f5a7482ffa6dc024a45f1deb8a6bbe534410b32f978680ff3f2` |
| `experiments/NATURAL17LEARNERREPLAY5/manifest.json` | `cf6140e25e74c72bfb75f7feab41ab716b3b110809b5a93f9b227869e28e3a54` |
| `experiments/NATURAL17LEARNERREPLAY5/external_controls_plan.json` | `7cf32eb12bc42544f2054d0ca95463500b33f9e3c1fd870c48913ecea5dc8ab7` |

Remaining risk: the terminal turnover proof depends on reliable manager journal delivery and retention during this one-shot job; missing or extra records produce a blocked result. The wrapper's receipt behavior has only CPU fixture coverage, not a live transient-unit run. A different reviewer must inspect the exact frozen files and parent must perform fresh six-GPU/host/lease admission before any live execution.
