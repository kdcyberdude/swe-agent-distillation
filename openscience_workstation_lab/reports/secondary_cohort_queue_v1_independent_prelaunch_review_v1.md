# Independent secondary queue1 prelaunch review

**Rejected. No approval marker or individual runtime approvals issued.** Exact package `60a3520dace094cc87fc2fb9c4fbf0ed7e26de13dd1449461298326512232230` and88 live/archive/fullSHA-stat pins match; six inherited CPU controls pass. Two actual-main CPU reproductions block launch.

| Severity | Location | Finding |
|---|---|---|
| P1 | secondary_cohort_queue_v1.py:107 | First task4 fails with FileNotFoundError: task_04 directory is never created before attempt.json. Actual main reaches this failure before any lease launch. |
| P1 | secondary_cohort_queue_v1.py:89 | Review gate fails to compare immutable admitted manifest to candidate. With temporary directory supplied, changed command `/usr/bin/true` and CPU9 are accepted and reach the first mocked lease launch. |

JSON `183065eb536bb47e75bb153ea888bacca00eca8211b8505def323c535cd0ed65` binds exact source map and preserved reproducible evidence. Fixtures use synthetic approval/predecessor/state and temporary output only; no GPU/model/Docker/unit/shared lease action occurred. Frozen sources/candidates and prior artifacts remain unchanged. Author18 dryrun evidence was retained; further optional dryruns were stopped once actual blocking defects were reproduced. A separate version must create attempt directories create-only and validate every immutable admitted field before launching.
