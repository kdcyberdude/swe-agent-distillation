# Bounded host descriptor admission

The failed graph screen created 125 empty episode directories in its first
0.162 seconds. Copying `server_config.json` failed with EMFILE outside the
episode error handler; the original 768-lane cohort therefore lost actors before
warm-up. The inherited queue soft limit was 1,024 descriptors, with hard limit
1,048,576. No native graph slowdown can be isolated from that failed campaign.

The new host-only wrapper budgets a CLI log plus two transient subprocess
error-pipe descriptors per actor lane, with 256 additional control descriptors.
For 768 lanes that launch envelope requires 2,560 descriptors. The wrapper sets
only its own soft limit to a fixed 4,096, retains the inherited hard limit, and
records admission before forwarding the original arguments to the unchanged
native runner. It fails before launch if the declared demand or hard limit cannot
fit. It does not catch file errors, restart actors or reduce the lane count.

Four CPU regressions pass in 0.13 seconds. A real isolated subprocess reproduces
EMFILE at the old limit, admits all 2,560 descriptors under the new bound and
closes every descriptor. Tests also cover insufficient resources and exact
argument/exception forwarding. No GPU experiment is run by these checks.

This is an additional per-job host resource bound. Queue, host and container
limits, all model/actor sources, task inputs, GPU-memory/context/error guards and
quality policy remain unchanged. The successful-screen audit remains strict;
the failed screen uses a separate retention audit. A clean measured comparison
and original quality qualification are still required.

See [test receipt](CPU_receipt.json), [test log](CPU_tests.log),
[wrapper](../../../../../training_perf/inference_adk_qat_fd_run.py), and
[startup failure evidence](../graph640_v502_cache/descriptor_exhaustion_diagnostic.json).
