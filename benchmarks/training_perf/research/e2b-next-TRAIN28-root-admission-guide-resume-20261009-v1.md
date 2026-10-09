# Original small-GRPO TRAIN28 preparation

The next independently eligible original TRAIN task is canonical **#28 `fastapi_13537`**. This follows canonical #27 under the frozen v3 TRAIN partition; reward or variance is not a task-selection criterion. The strict actual TRAIN27 reader closed C0 and retained six original zero rewards, the original zero-variance skip and `optimizer_updates: null`. This does not qualify a learner update or a complete GRPO cycle.

The original dataset row is bound in the prespec. Task28 uses base commit `3b4b5ab8c819dce27fbaf0aa0a9c74b7f3255ec0` and the existing 226,662,828-byte published snapshot. Its fresh clean reset has **not** run. No TRAIN28 outcome was read, and no collection or GPU job was dispatched during preparation.

Root can review and run the next bounded reset after allocating CPU45:

- Prespec: `e2b-next-TRAIN28-independent-selection-resume-20261009-prespec-v1.json`, SHA `cbcec6e48bab23727adcb06a9a4f53867e30ccdf3762f4ab2348c608f4d86b9b`.
- Reset preparation: `e2b-next-TRAIN28-reset-resume-20261009-preparation-v1.json`, SHA `c01d231fac68cb5be755d29c890365940a730800b76d43998783609466015a59`.
- Source proof: `e2b-next-TRAIN28-selection-reset-source-proof-resume-20261009-v1.json`, SHA `ed4cdc81bd304777c28e132ae73cf2aeae720d66122bd1087c6529fa059f226c`.
- Reset executable: `e2b_next_TRAIN28_snapshot_reset_resume_20261009_v1.py`. Its complete source is an exact metadata-only inverse of the original TRAIN27 reset executable. The upstream identity, clean tree, native reset, disk and RSS gates are unchanged.

Use the original root TRAIN27 reset-runner contract with new TRAIN28 output/preparation names: CPU45, empty CUDA, one math thread, 512 MiB combined monitor/process-tree RSS, worker alarm180s, controller210s, at most one HTTP request with1MiB response and4GiB temporary disk. Preserve exact upstream commit/tree checking and cleanup. Keep this work local; do not change queue notification services or GPU leases. The executable's self-contained AS/RSS limits do not replace the root runner's combined process-tree guard.

Expected actual result: `e2b-next-TRAIN28-snapshot-reset-evidence-resume-20261009-v1.json`. After reset C0 and a retained root receipt, materialize the task28 collector/group/episode/image and strict reader source facades with exact whole-source inverses. Bind the actual reset and snapshot SHA. Retain TRAIN27's current strict reader source-overlay admission route; the earlier reader's missing packet source overlay is a retained failure, not an acceptable next-task route.

The GPU and CPU drafts explicitly say `ready: false`. They are dependency drafts, not queue-validated manifests. Root must not enqueue them. Their concrete dependency is the actual reset followed by frozen source facades, full source proof and admission review. No fabricated reset SHA or unearned source qualification was substituted to produce a dispatchable packet.

The original collector resource proposal remains GPU0,5CPU/math2,64GiB RAM,30,000MiB additional GPU memory and1200/1290/1320s parent/controller/queue. Preserve original K6 seeds731731–731736,8steps,120s episodes,512-output,32768-context, q/graph/density/masks/grader/image/reset, qualified summary projection and8192 learner guard. Genuine variance remains unknown until actual grading. The CPU reader remains1CPU/math1,2GiB,110/150s reader/queue, empty GPU list. Root alone admits and dispatches jobs.
