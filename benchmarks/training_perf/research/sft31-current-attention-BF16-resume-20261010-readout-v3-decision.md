# BF16 V3 actual operation readout: runtime passed, numerical tails held

Both exact GPU0/GPU3 jobs closed C0 exit0 with two complete BF16 global operations each. Independent CPU45 readout verified188 checks: root admission/review, protected preparations/APs, exact manifests/jobs/launches/receipts, all71 current and archived source pins per card, original policy/reference joins, actual BF16/strict ledgers and cleanup. [Readout](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-BF16-resume-20261010-readout-v3.json) and [actual receipts](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-BF16-resume-20261010-readout-v3-actual-receipts.json) retain immutable pins and complete new significant-outlier metadata. V1/V2 failures remain preserved.

Each actual BF16 ledger is forward16/nested4/incoming-VJP-hook4. Strict warm2/productive2, backward calls/returns2, restored regions4, descriptor restoration, False5 and GPU accumulator/no completed-gradient staging guards passed. Final allocator0 and owned cleanup passed with no secondary errors. Peak allocator1,989,422,592B GPU0 and1,989,421,568B GPU3 remain under the admitted3GiB cap. No reference or FP64 contraction was run.

| Card | BF16 forward union | Retained FP32 forward union | BF16 backward union | Retained FP32 backward union |
|---|---:|---:|---:|---:|
| GPU0 RTX5090 |26.876ms|31.226ms|37.062ms|94.283ms|
| GPU3 RTX4090 |31.817ms|35.986ms|30.402ms|103.302ms|

These are intersected kernel/transfer unions inside one profiled retained operation, with save_on_cpu, synchronization and observer overhead. The controls are successful pinned V1 FP32 scalar evidence, reused without rerunning. There was one unprofiled then profiled operation per card, no ABBA. The source sm80 kernel template does not identify the physical card; actual capabilities are SM120/SM89. BF16 backward selected two fmha_cutlassB_bf16_aligned_128x64_k65536_sm80 instances at grid[1,32,1]/block[256,1,1]. No whole-training speed, hardware-limit or sustained-MFU promotion follows.

The unchanged pre-output policy remains SHA26ef7c50739bccc2803388bf4c00c7491adf1a0605db7238e0fd77c99dea19db. Aggregate accuracy is promising: Y relativeL2≈0.001660, gQ≈0.003286, gK≈0.003764–0.003773 and gV≈0.003224–0.003231 on both cards. All aggregate caps pass, but every per-output screen fails significant coordinate tails.

| Output | GPU0/GPU3 coordinate failures | GPU0/GPU3 row failures | GPU0/GPU3 exact-zero-row failures |
|---|---:|---:|---:|
|Y|2/2|0/0|0/0|
|gQ|56048/56103|2947/2949|32/32|
|gK|5816/5822|2/2|0/0|
|gV|1080/1078|0/0|0/0|

gQ row relativeL2 p95≈0.04733–0.04743 and p99≈0.49229; about4.8% of61568 rows exceed the declared0.05 cap. Retained FP32 controls already had22/24 zero-row and28/29 old row failures; their aggregate gradient error was≈0.00165–0.00169. BF16 increases the gradient error and tails, so legacy failures cannot be waived. The metadata reports32 mismatches among64 reference-zero rows but does not identify their row coordinates or maximum absolute residual, so first-token locations are not independently established here. Worker-recorded quantiles were retained, not recomputed from tensors. FP32 reference/common-forward uncertainty remains explicit.

Repeat metrics are zero on both cards and the actual FP32 tensor-pair metric is null. Repeatability, hashes and final-weight differences are diagnostics, not numerical qualification. The policy was neither changed nor relaxed after outputs. No numerical, pilot, speedup, broader-quality or sustained qualification was promoted.

Board counter energy27.858J/36.311J brackets the profiler and includes idle/observer overhead. Actual counter timestamps/coverage around a common learner productive interval are absent; same-interval power/energy remains unqualified. Measured DRAM/PCIe/P2P bandwidth is unknown. The active target remains >=25% weighted useful MFU across >=600 continuous productive learner seconds.

Minimum local D256 screen: use exact [local metadata](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_native_attention_control_update1_capture_resume_20261009_v2/worker/control/native-attention-fixtures/local.json) SHAb4c49b0f40a13bd1912f15cdfd568739b9c3e0f01d0264d15213ed21be27261d, the pinned original [reference producer](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_native_attention_GPU_accum_FP32_operation_resume_20261009_v3/worker/operation.json) and original AP local join. The retained local reference SHA2fbf97c3b2de591b66389c1253f6269e15e8e96275967da0e27056d31e3864dd and BF16 payload SHA5925fe4b244b39ef6bacce98f774215233819df814e1cfa684d9d2cbf6582138 remain unopened. Local Q[1,32,1924,256], KV[1,16,1924,256], gO[1,1924,32,256], groups2/window1024/scale1 and all exact represented strides/scalars/masks must join before reference reuse. It needs a local-only admission/scope seam, replicas1 and a scalar proof of the sliding mask and expected16/4/4 runtime ledger. Candidate/reference policy and ordered outer FP32 sums stay unchanged. If root finds it useful after tail review, bound the candidate to two complete operations/card on GPU0/GPU3,60s worker/75s whole-job, hard8call ceiling, host4GiB/allocator3GiB/incremental-board4GiB/artifact64MiB; no new reference or control rerun by default. No local job or descriptor was prepared or dispatched.

Reader scope: CPU45, CVD empty, math1, AS512MiB;0.0344s, RSS24576KiB,4,517,429B plaintext source/metadata including source-snapshot hash joins. No framework/GPU/tensor/reference/raw-trace/archive-container payload access.
