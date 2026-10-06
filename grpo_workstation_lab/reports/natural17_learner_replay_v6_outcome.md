# NATURAL17 six-rank learner replay V6 outcome

The measured replay failed the frozen numerical gate on all six ranks. It completed the exact 1,302-prompt plus 183-action full forward and sampled prefix forwards, saved all six score arrays and exited deliberately with code 1. No optimizer ran. This is a numerical failure with usable measurements, rather than an incomplete load or timeout.

[Parent terminal audit](../experiments/NATURAL17LEARNERREPLAY6/parent_terminal_numerical_audit.json) recomputes every comparison from the frozen NATURAL17 server scores, verifies all rank-report hashes, and links the original invocation `9504feab578445f29b5e5d7daf207005` to main PID67037, its start/exit receipts, one manager journal start cursor and empty original process/cgroup. The monitor itself rejected the nonzero main exit before classifying the saved numerical arrays; its failure remains recorded. The parent audit does not convert it into a passing replay.

| GPU type / ranks | Mean absolute difference, nats | Maximum absolute difference, nats | Sampled suffix maximum at midpoint | Gate |
| --- | ---: | ---: | ---: | --- |
| RTX5090 / 0,1,5 | 0.011730793 | 0.162713170 | 0.101461649 | Failed maximum and suffix screen |
| RTX4090 / 2,3,4 | 0.011070596 | 0.206078053 | 0.083318710 | Failed maximum; suffix screen passed |

The predeclared limits remain mean ≤0.02 and maximum ≤0.10 nats. The three arrays within each GPU type are exactly equal. Comparing the two types on the same input gives mean 0.008538272 and maximum 0.147233963 nats. The largest 5090 server difference is action index121, and the largest 4090 difference is index156. These architecture and input-length effects require a mechanism diagnosis before this serving/learner path can admit the primary GRPO update. They do not establish a hardware impossibility or justify changing the limits. Earlier suffix and partial BF16-reduction diagnostics must be consulted before scheduling another numerical experiment.

Observed wrapper time was 497.689 seconds. The saved 93 telemetry rows show zero active-unit swap, minimum host available memory 207.649 GiB, and sampled used-memory peaks of 19,198/19,198/18,873/18,873/18,873/21,393 MiB on physical GPUs0–5. Per-rank allocator reserved peaks were 17.814 GiB on ranks0/1, 17.768 on ranks2/3/4 and 19.787 on rank5. This short no-update result does not qualify natural-context backward, K=6 real rewards, resume, compaction or the 32,768-input plus 32,768-output call.

Launch used the independently reviewed [V6 manifest](../experiments/NATURAL17LEARNERREPLAY6/manifest.json) through `orchestration/lease_run.py`, followed by the frozen V6 monitor and five-second telemetry. [Parent admission](../experiments/NATURAL17LEARNERREPLAY6/parent_admission.json), [lease invocation](../experiments/NATURAL17LEARNERREPLAY6/lease_invocation.json), [summary](../experiments/NATURAL17LEARNERREPLAY6/replay.json), all rank reports, logs and ownership receipts are preserved. Direct post-run checks found no selected GPU compute process, no Docker container and terminal learner/support units; shared leases were reconciled. Unrelated GPU6 work continued.
