# Installed Humming projection operation comparison

V261's independently audited five-second MTP capture assigns40.16–46.63% of
summed named-kernel time to Marlin on all six cards. Unlabelled graph internals
remain separate. That evidence supports testing the installed Humming provider;
V39 already rules out another blanket Triton or BF16-cache comparison.

The new worker reuses the original six captured BF16 inputs, original signed
int4/BF16 group32 matrices and twelve M128/M8192 FP64 oracles. It supplies the
real fused output partitions and required layer metadata before native Humming
conversion. FP32 accumulation and the resulting compute config are checked;
the original rounding-aware tolerances and64 actual rows/all output columns
remain fixed. Both native and candidate outputs must be finite BF16 values.
Only numerically passing cases receive10 warm/10 evicted256MiB eager timings.

Seventeen CPU metadata, precision and native-world lifecycle regressions pass
in the pinned image with no GPU devices. Converter bodies and communication
are mocked in the corresponding CPU cases. These checks do not execute or
qualify Humming conversion, signed-weight semantics, GPU numerics or speed.

The first preparation stopped before any GPU job/spec at two historical V39
source hashes. Its original source and failure receipt remain retained.
[V274](source_preflight_v274.json) reviews the two changes: the operation
launcher gained worker-script/decode routing, and the capture helper gained
an unused full-attention path. Imported device/hash functions and checkpoint
constants are unchanged. Both actual maintained Docker argv paths pass a
CPU replay with execution replaced by synthetic fixtures, including the new
worker, read-only inputs, physical UUIDs and resource bounds. No Docker process
or model executes in those fixtures. The new jobs pin reviewed current sources.

The [preparer](prepare.py) creates one queued operation job on each of physical
GPU0/2, capped at4CPU,22GiB container/24GiB host RAM and420s each, including
380s worker/20s cleanup. GPU6 is excluded. No job is created until the real
profile and CPU gates pass. Actual admission and results are recorded by the
shared queue; this source preparation does not imply a completed GPU result.

Both44-pin jobs were queued at19:45UTC on18October, started19:55:33/34 and
closed with exit1 at19:57:36/25 after123.20/110.78s. Actual identities match
GPU0/SM120 and GPU2/SM89. Every native Marlin case passes the initial numerical
readout, but Humming exceeds the fixed0.0625 outlier-excess/RMS limit in five
5090 cases and four4090 cases; observed failing excess ratios range0.0782–0.2438.
Bulk RMS and candidate/native RMS remain inside their limits, which does not
waive the separate outlier gate. Passing large-row cases show modest gains;
small-row cases include regressions. Failing cases receive no timing credit.
Both raw result files, all cases and saved tensors remain intact. No Humming
serving trial follows from these results.

The V275 auditor retains both terminal attempts, including failures, and
recomputes saved FP64 errors and timing medians on CPU. Its first enqueue
was rejected before admission because the preparation-script entrypoint
was outside `training_perf`; the original48-pin recipe and
[rejection](enqueue_rejection_v275.json) remain unchanged. A dedicated CPU-only
entrypoint resolves to the auditor and passes its delegated parser check.
V278 terminates on a direct host read of root-owned0600 output tensors.
Its51 source pins and54 copied queue/source/log files are retained. The
existing read-only exporter then copies both24,382,040-byte output files,
matching original SHA/size and preserving owner/mode/inode/mtime. V282
terminates at the same permission on the original FP64 reference before any
error comparisons; its55 source pins and58 copied files remain retained.

The reference is now exported read-only to an owned CPU-input path on Alex,
matching the unchanged48,767,352-byte original and manifest SHA. Original
reference bytes/metadata remain intact and excluded from Git/acting models.
An actual UID1000 preflight loads all three required files,24 tensor keys
each, with the correct BF16/FP64/int64 CPU dtypes and CUDA uninitialized.
The corrected60-pin V284 audit is queued with the original1CPU/4GiB/240s
bounds. It resumes byte-exact partial record copies and uses the verified
reference copy; formulas and numerical thresholds do not change. V284 ran at
21:05:16UTC and closed successfully after7.86s. Its independent recomputation
verifies all48 native/candidate-to-FP64 error comparisons,24 candidate/native
comparisons and every available10warm/10evicted timing median. All24 native
controls pass; Humming still fails five5090 and four4090 cases. The CPU audit
passes retention/recomputation while both GPU operation attempts remain failed.
V287 verifies all60 source pins and64 copied CPU queue/source/worker files.

No serving policy, precision or quality gate changes. CUDA-graph behavior,
full-model operation, paired task accuracy, ADK MFU, power/bandwidth and
sustained600s/all-ten-minute >50% remain separate requirements.
