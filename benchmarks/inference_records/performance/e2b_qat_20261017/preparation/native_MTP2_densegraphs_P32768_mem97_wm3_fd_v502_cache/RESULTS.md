# Native MTP2 dense-graph screen: rejected

The runner exits0 after874.1886seconds, without timeout. It records one task error
in the120second measurement after480seconds warmup. Canonical task#82
(`fastapi_14953`, rank5/lane17) ended without calling `submit_patch`. The official
status string `SUCCESS` does not make this a successful task. Its failure remains
in the campaign evidence; one dynamic trajectory does not establish causal
quality loss.

| Original runner measurement | Value |
| --- | ---: |
| Native-step useful MFU | 47.696728–48.685731% |
| Uncached prefill tokens/s | 95953.917 |
| Sampled output tokens/s | 15756.550 |
| Six-board mean power | 2904.870W |
| Same-window integrated board energy | 348584.365J |
| Aggregate DRAM read/write | 2047.652/576.998GB/s |

Per-GPU PCIe percentage counters and NVML throughput observations are preserved
in the [complete original measurement](runner_terminal/measurement.json).
Its native-step ledger is valid, with zero invalid requests and no measured
context failures. Those checks do not override the failed clean-task gate.
Both one-minute lower bounds remain below50%. The last independently closed
clean control remains48.659334–48.947909% MFU. This screen is unpromoted; different
dynamic trajectories prevent a causal slowdown claim.

[Terminal records](runner_terminal/) preserve the original launch/receipt,
measurement, descriptor admission, entry binding and task-failure metadata.
The original positive and invalid-ledger audits remain unchanged. A separate
[forensic CPU audit](failed_tasks_job.json) is queued: a genuine task failure is
mandatory, with `valid_short_screen` and `performance_qualified` forced false.
Original source/work/hardware/preemption/context guards remain. The
[archive derivation](failed_task_archive_derivation.json) requires all1,637attempts
and3,274snapshots. Actual CPU closure and complete archive are pending;
preparation is not a completed audit.

Only CUDA-graph capture buckets and private namespaces changed from the clean
MTP2 control. All34executable helpers, weights, precision, standard verifier,
P32768, max capture640, memory.97, watermark.03, B128/768lanes, 32K combined
ceiling and canonical14K state remain unchanged. Inputs are not uniformly full32K.
Sustained600seconds/all ten minutes above50%, no-loss task quality, and
equivalent-quality whole-job time/energy remain unqualified.
