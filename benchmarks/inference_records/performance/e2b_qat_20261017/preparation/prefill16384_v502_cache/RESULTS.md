# Audited P16384 native scheduling screen

The GPU screen exits0 after862.65seconds. Independent CPU closure exits0 after
28.28seconds, verifying819source pins,21same-window hardware artifacts, actual
native16,384token startup/CLI arguments, unchanged pip/Git seeds and all-six
work conservation. All1,710attempts and3,420retained snapshots are preserved,
including partial attempts. Original guards pass with no campaign context/task
errors, no observed preemption and the14Kadaptive threshold unchanged.

| Metric | Same120second post-warmup interval |
| --- | ---: |
| Useful MFU, native-step lower–upper |45.1827–45.6366%|
| Uncached prefill, native-step work |89,088.34tokens/s|
| Sampled output, native-step work |16,293.98tokens/s|
| Completed-call prefill |64,685.68tokens/s|
| Completed-call output |5,873.92tokens/s|
| Mean aggregate board power |2,892.69W|
| Observed board energy |347,123.05J|
| Aggregate DRAM read/write |1,879.52/635.69GB/s|
| Aggregate NVML PCIe RX/TX |145,836.88/78,564.00KB/s|
| Measured context/task failures |0/0|

The original480second warmup precedes the complete120second window. All-six
DRAM/PCIe coverage gates pass; power coverage is1.0. Minute MFU bounds are
45.60–46.79% and44.23–45.03%. Native-step rates include eligible work from
calls crossing window boundaries; completed-call rates cover another cohort.
The original FLOP policy excludes padding, prefix hits and uncredited work.

| GPU | Useful MFU lower–upper | Fully contained steps at16,384cap |
| --- | ---: | ---: |
| 0,5090 |42.16–42.29%|36|
| 1,5090 |39.96–40.31%|34|
| 2,4090 |52.22–52.79%|51|
| 3,4090 |50.44–51.26%|41|
| 4,4090 |50.58–51.48%|48|
| 5,5090 |39.49–39.63%|22|

All ranks reach the actual16,384admitted-token cap. These per-GPU observations
have different dynamic task/prefix histories and are not controlled hardware
speed comparisons. All three4090short values above50% do not establish the
requested six-GPU sustained milestone.

Only native batch-token budget8,192→16,384 and fresh namespaces change from
the audited V504 recipe. All34other frozen files and model/arithmetic/verifier/
actor/tool/input/sampling/stopping/cap policies match. The new short result
exceeds the earlier39.97–40.28% screen with higher prefill and sampled rates;
different trajectories prevent a causal or equivalent-work speedup claim.
Whole-job862.65seconds is not an improvement over V504's850.95seconds and is
not a matched equivalent-quality timing comparison. No whole-job energy
advantage follows from same-window throughput.

Host use averages23.62/26cores, no throttled periods,188.70GiB peak observed
memory and4.56%some-I/O pressure. LoggedDP0KV capacity falls34.47% to907,014
tokens. Maximum sampled KV fraction reaches97.18% onGPU2 and95.73% onGPU4,
with all six preemption counters staying zero. The smaller headroom matters
for any further supply/cache combination; separate gains cannot be multiplied.

The32,768context ceiling remains. In2,143completed calls fully inside the
window, median combined length is7,900and maximum29,524; none reaches31K.
Calls crossing boundaries lack eligible final usage here. Uniform useful32K
occupancy is not established. This is the new best audited short MFU screen,
with no600second/all-ten-minute>50%, zero-loss task-quality or equivalent-quality
time/energy qualification. The prior zero-margin functional quality result
remains inconclusive; no tolerance is relaxed or quality evaluation repeated.

Authoritative evidence: [closed audit](closed_audit_P16384_v502_cache.json),
[per-GPU conservation](per_gpu_work_P16384_v502_cache.json),
[GPU receipt](GPU_receipt.json), [CPU receipt](CPU_closure_receipt.json), and
[CPU source/result archive](../../runs_prefill16384_closure_CPU_v502_cache/retention_manifest.json).
