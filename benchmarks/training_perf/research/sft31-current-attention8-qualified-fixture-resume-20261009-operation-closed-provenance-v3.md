Operation V3 provenance passes; its numerical screen fails. The GPU1 job closed C1 at 18:43:54.340073Z after 10.446 seconds. The primary exception is the declared combined repeat/paired/FP32 absolute/zero-row gate. Both local/global cases completed, and strict allocator cleanup passed: initial/final allocation zero, peak 2,308,713,984 bytes below the 3GiB cap. Cleanup did not mask the numerical failure.

All 28 source pins match fresh live and actual queue-archive hashes. The admitted plan, manifest, command, launch clock, original GPU1 UUID and source-policy joins pass. Runtime source verifies inherited LAB shared/GPU1 exclusive FLOCKs and conflicting probes, then the UUID/SM120 guard before producing cases; returned descriptors are [4,5]. The actual control capture provenance, initial220, Adam1, cleanup and both immutable fixture metadata joins pass. The root's prior 472,843,552-byte input hash/admission proof is reused. This review reread no fixture/reference payloads. Exact RAM and NVML increment peaks were not exported and stay unknown.

All 48 numerical comparisons report finite values. Y, gK and gV repeat/paired/captured-native comparisons pass exactly in both cases. The failures are separate:

| Case | Component | Native repeat relative L2 | Candidate repeat relative L2 | Paired relative L2 | Native absolute coordinate failures | Native reference zero-row failures |
|---|---|---:|---:|---:|---:|---:|
| Local | Y | 0 | 0 | 0 | 2 | 0 |
| Local | gQ | 1.016e-6 | 1.171e-6 | 2.699e-6 | 68 | 19 |
| Local | gK | 0 | 0 | 0 | 16 | 0 |
| Local | gV | 0 | 0 | 0 | 9 | 0 |
| Global | Y | 0 | 0 | 0 | 2 | 0 |
| Global | gQ | 4.538e-6 | 4.527e-6 | 2.855e-6 | 37 | 24 |
| Global | gK | 0 | 0 | 0 | 3 | 0 |
| Global | gV | 0 | 0 | 0 | 1 | 0 |

Candidate absolute failures share the listed native failures. gQ also fails repeat/paired/captured-native screens. These observations do not isolate a candidate-only mathematical error. The independent FP32 analytic reference is an audited screen, with the declared precision limits; it is not an exact oracle. Native repeat variability and common reference outliers need diagnosis from retained data before attribution. All tolerances, reference arithmetic and cost caps remain unchanged.

The two FP32 reference files and bounded outlier coordinates remain available. Their recorded sizes were checked; this review did not independently rehash them. Host operation timings include synchronization/save-on-CPU and first-launch effects, with no matched ABBA or full-training measurement. Numerical, pilot, broader quality, complete-training, performance and hardware-limit promotion remain held; no speedup is asserted.

The CPU45 check completed C0 in 0.011 seconds, reading 1,457,373 source/metadata bytes under a 1GiB address-space limit. No framework, GPU, fixture or reference payload work occurred.
