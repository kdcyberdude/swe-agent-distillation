# Closed private snapshot-cache screen

GPU502 exits0 after884.16seconds. Independent CPU closure exits0 after16.48s
and verifies all831source pins,21hardware artifacts, original work/context/
error guards and per-GPU work conservation. All1,464attempts and2,928retained
snapshots remain preserved, including incomplete attempts. Native MTP4 and the
standard verifier are exercised on all six ranks. The original model, QAT/BF16
arithmetic, attention policy, task/tool/sampling/stopping/cap policies remain.

| Metric | Same120second measured interval after480second warmup |
| --- | ---: |
| Useful MFU, native-step lower–upper bound |33.7488–33.8690%|
| Uncached prefill, native-step work |59,582.94tokens/s|
| Sampled output, native-step work |16,200.89tokens/s|
| Mean aggregate board power |2,546.79W|
| Observed board energy |305,614.68J|
| Aggregate DRAM read/write |1,761.45/501.34GB/s|
| Measured context/task failures |0/0|

All-six DRAM/PCIe coverage gates pass; board-power coverage is1.0. Native-step
rates include eligible unfinished calls crossing measurement boundaries;
completed-call rates use a different cohort and are not interchangeable.
Warmup includes one context failure and one task error, with adaptive threshold
14K→13K; both remain in the original receipts. The clean measured short-screen gate
passes; no task-quality or sustained-performance gate is promoted.

The separate first-setup selection audit takes2.04seconds and passes eight
CPU boundary/negative regressions. All1,091completed first extractions emit
one private-copy event with the admitted manifest;166are entirely within the
measurement window. No observed first extraction falls back. Of1,464actor
logs,359do not reach a completed observed extraction and14record extraction
exceptions without a copy-hit event. All14end after measurement, earliest
0.0699seconds beyond its end. These partial outcomes remain explicit; their
individual causes are not inferred from timing alone. Prefix hashes and all
partial stage records are retained in the CPU audit.

For166fully contained first extractions, median wall/CPU time is7.3537/0.1627s;
baseline Git's separate180-record cohort has median0.3232s. Host use averages
21.36/26cores, no throttled periods,186.82GiB peak observed memory and57.81%
some-I/O pressure. Page scans and file refaults remain substantial. Compared
with the native stage cohort, CPU extraction cost falls while loaded wall
cost does not; different task histories and cohort weights prevent causal
attribution. The earlier isolated3.521× extraction ratio is not a serving
speedup. This cache-only candidate is retained without promotion; the
[shared-Git screen](../shared_git_loaded_v504/RESULTS.md) remains best at
39.97–40.28% useful MFU.

The cache costs21.13GiB and273.43seconds to build in the prior CPU admission.
Actual serving pre-fork validation costs61.295seconds outside the campaign
but inside its884.16second receipt. No equivalent-quality whole-job time or
energy improvement follows from this short dynamic-trajectory comparison.

The32,768combined context ceiling is preserved. Of2,456completed calls fully
inside measurement, only two reach31Kcombined tokens; their median combined
length is7,493and maximum32,512. Uniformly useful full32K occupancy is not
established. Sustained600seconds/all-ten-minute>50% MFU and zero-loss task
accuracy remain open. The earlier functional zero-margin comparison stays
inconclusive, with no tolerance relaxation or repeated quality evaluation.

Authoritative evidence: [closed work/hardware/retention audit](closed_audit_v502_cache.json),
[per-GPU conservation](per_gpu_work_v502_cache.json),
[cache-selection summary](cache_selection_audit/summary.json),
[GPU receipt](GPU_receipt_v502.json),
[CPU closure receipt](CPU_closure_receipt_v502_cache.json), and
[CPU selection receipt](CPU_selection_receipt_v502_cache.json).
