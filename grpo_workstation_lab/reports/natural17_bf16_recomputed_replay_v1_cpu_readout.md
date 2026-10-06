# Typed BF16 natural-policy replay candidate

Observed 2026-10-01. **Frozen source67 candidate rejected by independent prelaunch review. No real replay has run.**

[Independent review](natural17_bf16_recomputed_replay_v1_independent_prelaunch_review_after_reset.md) reproduced a P1: the planned monitor uses `/usr/bin/python3`, but its new eager BF16-policy import requires Torch. That exact command fails before enforcing controls. The author monitor dry run used the benchmark virtual environment, masking the planned-interpreter failure. Preserve this rejected source67 package and repair the interpreter/import route in a separate full-model version. Separately, actual GEMMATILEDKERNEL2 failed its primitive Q/K gradient gate; no passing kernel prerequisite exists.

The old source43 replay uses FP32 adapters and cannot qualify the separate source58 BF16 learner. This new no-update entry selects the actual nested factory and BF16 native LoRA formula, replaces the cached FSDP initializer before the old worker executes, and restores bindings on exit. The actual full60 meta topology has q60/v50/qNorm60/MLP60, rank32/alpha64, BF16 base/adapter parameters and tied embedding/head.

## Evidence and scope

- [Machine record](natural17_bf16_recomputed_replay_v1_cpu_candidate.json), [frozen candidate](../experiments/NATURAL17BF16RECOMPUTEDREPLAY1/candidate_manifest.json), [external control plan](../experiments/NATURAL17BF16RECOMPUTEDREPLAY1/candidate_external_controls_plan.json).
- Candidate SHA256: `5e3640ac136dd788d2818a40e384908a0166d57fef1dc98edd09c89407de387e`; control: `dcc126e76d84319f101a45bf11cbe0d96971db9904128ed10797017ef75de77d`.
- Seven unique CPU checks and two CLI dry runs pass. All six simulated ranks construct the real full60 BF16 meta policy and reach the new cached initializer before a deliberate mocked loader cutoff. No checkpoint values, CUDA, NCCL or FSDP loading ran.
- Actual scorer/terminal code consumes fabricated numeric/profiler/process/unit/journal fixtures. All 183 original natural-action scores, token IDs/action positions and additional 1/2/92-action prefixes remain required. Original mean 0.02/maximum 0.10 nat actor tolerances apply separately to every prefix. One test demonstrates direct first-prefix failure while the prior full/suffix checks pass; terminal publication correctly reports failure.
- Terminal parity publication follows the original complete source/journal/empty-cgroup audit and binds worker PID/start/UUID/invocation/manifest, source58, BF16 formula/dtype, loaded values and actual dispatcher counts. The kernel2 terminal review must contain both actual manifest/result hashes; all four raw tensor archives must match.
- Initial source67 archive and failure summary retain missing `os` and fixture keyword errors. Full first stdout was not captured to a file. The affected three-check rerun retains raw stdout for a stale duplicate manifest source map; correcting both source maps let the one remaining factory test pass. The final added terminal-hash check also passes. These are CPU construction/fixture/packaging failures, not measured numerical or CUDA results.

## Admission and later work

The draft requests all six GPUs, port29678, zero Docker, sixteen CPU threads, 120 GiB estimated host use plus 40 GiB reserve, and 900+90-second main bounds. Its executor checks effective limits/cgroup/complete lease and publishes create-only atomic receipts. External monitor/telemetry retain original ownership/stop controls. Fresh aggregate support resources must also be reserved before worker release.

After a separately reviewed arithmetic correction passes actual tiled CUDA, supply a new full-model entry selecting that exact backend/learner source and repairing the planned monitor interpreter. Review its exact commands and complete controls before fresh exclusive resources and one no-update attempt. Preserve full/raw prefix scores and classify a gate failure without relaxing tolerances. Successful initial zero-adapter parity would qualify only that scoring path. Real prepared-segment trained-policy parity, genuine K6 rewards, 32768 backward/update/export/sync/distributed resume, memory/time/quality and full inference/32768+32768 targets remain open.
