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
The original positive and invalid-ledger audits remain unchanged. The separate
[forensic CPU audit](closed_failed_tasks_v502_cache.json) completed successfully
in45.9368seconds. It verifies1,079original GPU source pins,21hardware artifacts,
zero full-campaign preemptions/context failures, and the genuine task failure.
It forces `valid_short_screen` and `performance_qualified` false; all original
source/work/hardware/context and preemption guards remain. The positive per-GPU
performance helper is deliberately not invoked.

The [complete archive audit](complete_evidence_file_manifest_v502_cache.json)
passes all1,637attempts/3,274snapshots,35,604payload checks and1,655,375,307payload
bytes. The CPU archive contains463files/28,524,378bytes. All completed, partial
and failed attempts remain included. The manifest lists39,900retained files for
scoped Git retention. Original raw bytes and permissions remain unchanged.

Only CUDA-graph capture buckets and private namespaces changed from the clean
MTP2 control. All34executable helpers, weights, precision, standard verifier,
P32768, max capture640, memory.97, watermark.03, B128/768lanes, 32K combined
ceiling and canonical14K state remain unchanged. Inputs are not uniformly full32K.
Sustained600seconds/all ten minutes above50%, no-loss task quality, and
equivalent-quality whole-job time/energy remain unqualified.
