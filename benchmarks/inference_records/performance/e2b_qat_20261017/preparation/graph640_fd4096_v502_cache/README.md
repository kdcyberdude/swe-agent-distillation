# Corrected host admission for the P16384/CG640 screen

Preparation verifies 905 source pins and preserves all 34 model/actor/helper
files from the invalid graph screen. Its native graph configuration, model,
precision, MTP4 standard verifier, attention/q5 guards, B128/DP6/API6/.95KV,
P16384 and 32K ceiling are unchanged. Fresh port/state/output paths and the
host-only descriptor admission wrapper are the differences. Configuration
inversion reproduces the old configuration; the canonical 14K initial state
retains its exact hash. Unchanged native fork/setup sources reuse the qualified
preload and two-private-fork witness.

The previous campaign lost 125 actors during initialization under soft NOFILE1024.
Its partial-work MFU is not a controlled graph comparison. Four CPU regressions
now reproduce that shortage and verify the declared 2,560-descriptor launch
envelope under a fixed per-worker soft limit of 4,096. The inherited hard limit
and queue, host and container settings remain unchanged. Errors remain fatal;
no lane, numerical, memory, context, quality or preemption guard is relaxed.

Cost remains exclusive GPUs0–5, 26 CPUs, 208 GiB queue/200 GiB Docker RAM and
1,800 seconds, including 480 seconds warm-up and 120 seconds measurement.
Independent closure is prepared with 929 pins and exact inverse derivation of
all original successful-screen checks, plus actual descriptor-admission checks.
An orchestration path-type error occurred after source derivation and before job
creation; its receipt is preserved and the corrected manifest passes all hashes.

Queued at 21:37 UTC after the failed-screen CPU closure and independent archive
verification pass. All 38,744 retained files, including complete/partial/empty
attempt evidence, are committed in `89e61b17b4e`. Admission rechecks all 905 GPU
pins, 929 CPU closure pins, 35 prepared files, the exact initial state, ports,
disk margins and live queue owners. See [enqueue checks](resource_enqueue.json)
and the [archive verification](../graph640_v502_cache/failure_evidence_git_verification.json).
The queue retains existing leases, SFT priority and resource admission.
The candidate still needs a clean full-cohort measurement.
The older GPU-ngram 640 failure remains retained; neither graph
speed, actual replay selection, useful full32K occupancy, zero-loss task quality,
sustained >50% nor equivalent-quality job cost is established by preparation.

See [contract](contract.json), [preparation proof](CPU_preparation.json),
[GPU job](job.json), [closure derivation](closure_derivation.json),
[CPU closure job](closure_job.json), and [descriptor admission tests](../fd_admission_v502_cache/README.md).
