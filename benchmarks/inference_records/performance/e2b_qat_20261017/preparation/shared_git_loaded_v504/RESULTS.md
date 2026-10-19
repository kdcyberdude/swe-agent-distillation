# Audited shared Git pack screen

V504 closes with exit0 after850.95seconds; CPU505/506 closes with exit0 after
40.97seconds. All779source pins,21hardware artifacts and per-GPU conservation
gates pass. The post-run seed retains every one of its256original pack/index
files, hashes, sizes and modes. All1,648attempts and3,296retained snapshots
remain preserved, including partial attempts.

| Metric | Same120second measured interval |
| --- | ---: |
| Useful MFU, native-step lower–upper bound |39.9736–40.2769%|
| Uncached prefill, native-step work |77,758.93tokens/s|
| Sampled output, native-step work |15,196.55tokens/s|
| Completed-call prefill |53,207.46tokens/s|
| Completed-call output |5,195.08tokens/s|
| Mean aggregate board power |2,702.48W|
| Observed board energy |324,297.78J|
| Aggregate DRAM read/write |1,683.34/553.63GB/s|
| Aggregate NVML PCIe RX/TX |137234.98/68166.88KB/s|
| Measured context/task errors |0/0|

Native-step rates include actual work for calls crossing the measurement
boundaries; completed-call rates cover their own eligible completed cohort.
They must not be interchanged. All six DRAM/PCIe coverage gates pass, with
power coverage1.0. Actual completed-call prompts span941–28,211tokens under
a32,768combined ceiling; this is not uniformly full32K work.

This is the new best audited short useful-MFU screen and passes the original
short-screen error/context gate. It does not establish a causal speedup across
dynamic trajectories, sustained600seconds/all-ten-minute>50%, or zero-loss
acting-model quality. The original numerical and quality policies remain.

Host use averages24.52/26cores with no throttled periods. Peak observed memory
is181.39GiB. Host some-I/O pressure is5.40% and page-scan counters remain flat,
versus56.28%some-I/O pressure in the older V476 cohort; this comparison does not
isolate causality. Native running requests average103–117perGPU under the128
cap, with near-zero waiting and no preemption. Natural workload mix differs:
5090ranks have more sampled output and smaller mean query counts per step; the
per-GPU MFU values are not controlled architecture speed comparisons.

A separate verified snapshot-copy candidate is already queued by its owner.
The remaining gzip/decompression and private-copy CPU cost is a useful next
test: any combination with immutable pack sharing must first retain native
file/metadata/Git/isolation gates and bound its complete preload validation.
It is not admitted as a serving change by this receipt.
