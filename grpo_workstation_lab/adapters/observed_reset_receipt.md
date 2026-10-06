# Observed clean reset lifecycle

The helper prepares exactly one fixed #5 or #6 case reset under the active prospective v3 contract (SHA256 `1cc160e353b3ce8c11d041deb7233940037a7174f2fc1de5b4c82c33dfa82bb3`). It does not query the model, execute an actor command, or run the verifier. Run it only under the parent-owned Docker lease.

Scheduler mode (example for task #5 FIRST):

```bash
GRPO_LAB_BOUNDED_DOCKER=1 /home/kd/anaconda3/bin/python grpo_workstation_lab/adapters/observed_reset_receipt.py \
  --case-id APV2-F14301-FIRST --seed 202609281751 \
  --policy-condition zero_adapter --policy-version qat-base \
  --output-dir /absolute/new/path/APV2-F14301-FIRST-reset --hold --hold-seconds 1700
```

The output directory must not exist. The command writes `reset_receipt.json` after actual snapshot extraction, new Docker creation, and sandbox bootstrap. It records the snapshot HEAD before bootstrap and the baseline HEAD after bootstrap, checked in both workspace and container; bootstrap's observed command return codes must all be zero. The receipt is **preliminary**: `external_lease_verification=pending` until the first-call capture checks the active holder unit and same live container. The first-call input manifest must add exact request message/tool hashes before sampling. The reset receipt also contains the container ID, Docker argv, frozen v3 SHA256, a **1,800-second container TTL**, a **1,700-second maximum elapsed time from reset start**, and `docker rm -f` cleanup command. The Docker container itself runs `sleep 1800` under `--rm`, so it expires even if the holder process dies. The holder's requested duration is also capped by the time left in the 1,700-second reset window, including setup time. With `--hold`, the process remains active and checks container liveness at least every two seconds. On SIGTERM, SIGINT, timeout, or liveness failure, it synchronously removes the container, checks that Docker no longer finds it, writes exclusive `hold_outcome.json`, and exits. The parent must keep this process under a persistent scheduler with `docker_slots=1` until the actor/tool capture finishes, then stop it with SIGTERM and check `hold_outcome.json` says `status=removed` and `container_absent_after_cleanup=true`. The original `reset_receipt.json` is historical observation; it is not proof the container remains live after the hold process exits.

`--manual-diagnostic` is the separate one-shot mode. It leaves a live container and prints the explicit cleanup command, so it is ineligible for scheduler admission. The CLI requires one of `--hold` and `--manual-diagnostic`; it cannot silently choose one-shot mode.

The process handles ordinary SIGTERM/SIGINT and timeout. No in-process `finally` can run after SIGKILL, kernel/host crash, or sudden power loss; the 1,800-second Docker sleep/`--rm` bounds a surviving container if Docker remains healthy. The parent must still reconcile Docker absence after abnormal exit. If startup fails before a container ID becomes observable, the helper saves a failure receipt and cannot prove that Docker did not briefly create a container; the parent must reconcile Docker state before proceeding. The helper itself does not start any GPU or model service.

Mocked CPU checks: `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_observed_reset_receipt.py`.
