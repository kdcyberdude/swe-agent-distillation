# Secondary cohort queue V4 independent prelaunch review

**Prelaunch approval withheld.** The source and CPU controls pass, but the frozen original7 handoff is no longer applicable. No approval marker is issued.

V3 admitted canonical **#8 requests_7505 at 22:18:57 UTC** while review ran: PID640755/start5561951/Invocation81950e2c5ed74442993e784b6744f15c. Its attempt SHA is `92ef14543e5fcac49bfd6077c282486c6c0867d7168ee82a275ab22024373ad2` and original-owner SHA is `d7f1fda91cf038d8f8f5810117728d2bb50239883c85841d65ab76fd5b735f44`. The prepared root handoff correctly rejects this through `no_successor()` before stopping V3. Preserve task8; a separate frozen successor must bind its exact predecessor identity and the remaining13 rows.

## Exact reviewed files

- Candidate package: `8fa30003dd277e451a6b384c8ebd4e76bcb97daad1ddf2b32bff564c753d270a`.
- Controller manifest: `9e3464183ac8f54dc0a4f8b43dd3c31dcf588faef85de08526b1fc23f44485d5`.
- Prospective queue: `01cae2e8779b47acf35919ba51fca533d5dce74cf24a0fa2202c9ffe172e1f8d`.
- Prepared root handoff script: `ee6245446dd142ee722ce6f5d5a1a6b42edae9bf05a2750da13cd2391e0a7ea0`; archived in reviewer evidence, never executed by reviewer.

## Passing evidence

All165 live source hashes,146 read-only archives,19 full large-source hashes and exact stats, and all14 candidate/runtime26/review pointers match. All153 original pin values remain unchanged. Code differs from reviewedV3 only in output path and marker. The new 1CPU/2GiB/zero-GPU/zero-Docker controller bound is `15 × (15000 + 90) + 90 = 226440` seconds, with90-second stop bound.

Six existing lifecycle controls pass against actualV4. Separate reviewer fixtures execute actual main through one mocked lease launch, returned invocation/PID ownership, full actor-ID absence, selected-GPU-clear checks and temporary lease reconciliation. Changed predecessor/lease PID/review marker/package SHA/review SHA reject; the six-GPU-ready flag yields before dispatch. Unchanged14 dryruns are reused from pinned V3 evidence.

Initial reviewer audit assumptions about descriptive metadata, predecessor representation and unused completed-task review pointers failed and were corrected in separate scripts; every original failure is preserved. The later task8 assertion is an actual changed handoff prerequisite. Final complete source audit passes and records that prerequisite as false.

The root script preserves original task and repeat-controller ownership, stops only the original V3 controller, checks successor races before and after stop, reconciles only that controller lease, and verifies returned ownership/effective bounds. Its proposed fresh aggregate caps are22CPU/212GiB/2Docker including actors; inherited28CPU/208GiB metadata is not a measured current reservation.

## Scope

Read-only files, CPU mocks, temporary reviewer state and new immutable reviewer artifacts only. No GPU/model/HTTP/Docker/unit/lease operation occurred. No code defect was reproduced in the narrow lifetime change. This report grants no launch, retry, task-quality or numerical-training qualification.

Full source map, reused individual approvals, evidence hashes and preserved failures are bound in the companion JSON SHA `d9e04bc30c20fa760165dec3561e6b9c7403db39202c9fa5c66384c8965429c9`.
