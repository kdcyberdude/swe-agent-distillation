# V10 / QAT service8 original terminal failure review

Decision: **failed bootstrap before generation; exact original actor independently absent**.

Task #9 (`fastapi_14492`) failed after 1.822 seconds before model or hidden verifier calls. Original PID275104 / start2833612 / invocation188b87ae7f674b53a7e1dbeacee636c6 is gone; its original unit reports failed, exit1, no restarts, empty cgroup. Journal confirms that exit.

| Severity | Location (file:line) | Finding |
| --- | --- | --- |
| P1 | openscience_workstation_lab/adapters/run_one_openscience_v10.py:168 | Default-root actor with cap-dropALL cannot traverse host UID1000 workspace mode700. Actual sandbox setup raises PermissionError before bridge/CLI. `.git/info` is mode755. |
| P2 | openscience_workstation_lab/adapters/run_one_openscience_v10.py:125 | Lowercase Docker `no such object` is rejected by the capitalized absence check after exact-ID removal, leaving an unresolved cleanup record. |

## Exact cleanup and request evidence

Actor `37aaf2982a14606eacca6c74f4e10657d32597ce18671c6446da95a3cbaee7dd` and name `openscience-task-v9-275104-17faa3666fc4` are independently absent by read-only Docker inspect; neither appears in Docker ps-all. No running Docker containers were observed; unrelated stopped containers remain. Saved result keeps `unresolved_container` and lacks `actor_removed`, as originally written. The helper's saved ownership proof and post-removal error support removal sequencing; no raw successful rm output was retained.

No CLI/events, telemetry requests, patch or verifier artifacts exist. Host relay and telemetry cleanup are recorded, and relay socket is absent. The service's existing three request plus three post-request receipts exactly match the prior capacity5 terminal qualification. Source ordering and actual bootstrap trace confirm this task never reached model generation or verifier.

## Original service and immutable bindings

At 2026-10-01T14:55:55.777158+00:00, original V8 PID243834 / start2527583 / invocation24bcf3ecbd5b4d7c847e7fb1a9df02e5 passes the real live gate twice unchanged. Actual command and all three private resident receipts require max_model_len32768; selected resident bytes and original promotion/pre-attestation linkage pass. This retains the prior configured32768 capacity qualification and makes no task-quality or full-resident-equivalence claim.

Candidate package SHA256: `a0641675ac72413fc0e8a8c39529a81bcd309ea287b8a027888fd0aa052355e1`.

Manifest SHA256: `9f3a6e26dddcab622616b1d39126dde75ac35c8782a8c4228d97b0a573a2a519`.

Result SHA256: `04c8f7458f0b4c00a73dddae340b05ba86dc037aa411d61c84cea29310fb51ed`.

All99 live source hashes, archived copies and large binary identities still match. The full source map, runtime receipts and evidence hashes are in the adjacent JSON. Conditional prelaunch review SHA256 `45a66922bfa997058af67aefb1ffb1fc06543c73deb5fbb67ea62cd0616110b3` is preserved; its CPU evidence did not establish this actual bootstrap integration.

## Scope and preserved audit failure

No runtime work was rerun or changed. The first read-only audit attempt with system Python failed because torch was unavailable; its stderr is preserved. The actual benchmark venv audit passes. This review issues no launch approval. Its live service check is terminal-only and omits future-task lifetime admission; the observation follows the earlier approximately14:51UTC admission window. A successor needs a fresh independent source review and the actual full-lifetime gate. V11 is outside this report.
