# GPU3 R32 GPU accumulation: actual independent readout

The actual queue receipt is C0 (10.606s), with flags restored, zero final allocator,2.130GiB-byte-count peak below3GiB and no secondary cleanup errors. All16 component records (Y/gQ/gK/gV in CPU/GPU local/global arms) are finite, exactly repeatable and exactly equal to the CPU accumulator control. These are runtime and paired-regression results; absolute numerical qualification remains held.

| Case | Profiled CPU ms | Profiled GPU ms | Backward CPU/GPU ms | Board energy CPU/GPU J |
|---|---:|---:|---:|---:|
| local | 124.576 | 100.092 | 93.534/70.555 | 26.368/17.523 |
| global | 179.132 | 150.923 | 144.564/115.795 | 59.398/44.037 |

These are single ordered operation screens. The first local CPU arm starts with a210MHz SM-clock reading versus2595MHz for GPU; global reads2595MHz versus2745MHz. Profiler and clock/order effects prevent a controlled performance claim. NVML energy covers the profiler interval, includes idle/observer overhead and excludes CPU/RAM/PSU. No whole-job, training, MFU, bandwidth or equivalent-quality gain is established.

Original absolute FP32 reference failures remain identical across CPU/GPU arms. LocalY/gQ/gK/gV fail; globalY/gQ/gK fail and gV passes. LocalgQ has18 row and18 exact-zero-row failures; globalgQ has28 row and22 exact-zero-row failures. Matching CPU values does not resolve reference uncertainty or those gates. All numerical/pilot/performance/broader/hardware flags stay false.

The protected AP/MF, real job/launch/receipt commands, physicalGPU3 UUID and inherited lease-guard completion join. All four arm strict helpers restore their private classes and False5 with expected2warm/2productive regions,4region restores and2complete returns. A reported lease is evidence of the completed owned run, not current GPU availability.

Fresh current and archived hashes were checked for53 of54 registry members. The remaining historical raw-trace registry member was deliberately not read; its declared launch/runtime-admission pins and current/archive sizes join, but fresh postrun whole-source hashing for that member belongs to root canonical closure. The four new raw traces and reference/tensor payloads were not read or hashed by this independent pass.

Scope correction: the prior source-review whole-registry SHA sweep included a2,648,766B historical raw trace because it was listed among source pins. That exceeded the no-raw-trace instruction. Its frozen review is preserved; this readout records the correction and excludes all trace payloads. Numerical/source checks remain unchanged.

The next useful bounded decision is architecture portability on SM120 after root canonical source/lease closure and explicit cost admission. Keep the final CPU casts/staging, original order and numerical policies. A passing pair may support a later training diagnostic; no best-configuration promotion follows automatically.
