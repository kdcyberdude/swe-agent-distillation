# Secondary cohort queue V6 independent prelaunch review

**Rejected; no approval marker.**

| Severity | Location | Finding |
|---|---|---|
| P1 | `queue_actor_ids_v1.py:25` | Substring workspace/image checks accept foreign launch fields and return a proof naming the expected workspace. |

Actual helper calls accept `<bound>/episode/workspace-foreign` and `gemma-swe-sandbox:publicevil`. Actual queue `terminal()` then accepts the unrelated recovered CID as absent and ends a temporary original lease. Parent unit and Docker/GPU responses are explicitly mocked; no real runtime operation occurred. The still-present actor check remains strict, but does not repair incorrect provenance when the recovered foreign ID is absent.

All182 live hashes,163 read-only archives,19 full large-source hashes/exact stats, unchanged167 original pins and12 candidate/source26/review pointers match. Nine existing CPU controls pass; their foreign cases miss these prefix collisions. Source/runtime196260+90/1CPU/2GiB/zero-GPU/zero-Docker controls are bound but not approved.

- Package: `6659b17283344e8f3973aa9b0413c41d15be983105154191e94677035d48cf9e`.
- Controller manifest: `9d6f682230737480550ca0881099a951d4780edc2f2e37bc25cec8860dd28c4c`.
- Prospective queue: `c3f419aca553cbe9add5da99d852efdc4932e8aed527c1ffd5fbb16160526d83`.
- Helper source: `8990a7a38fbe99af829070d5b378427329b51a14f2c4daf294f9ee774e0dc3dc`.

Preserve all V6 files and receipts. A separate version must bind exact launch fields/tokens and reject these collisions while retaining original terminal/absence/monitor/source/lease guards. No launch/retry, task-quality, quantization or training qualification follows. Companion JSON SHA `1d0f7943b81e906edd9a9b7628ab5d456e16188f273234bd5c064c2d9e045572` binds all sources and raw CPU evidence.
