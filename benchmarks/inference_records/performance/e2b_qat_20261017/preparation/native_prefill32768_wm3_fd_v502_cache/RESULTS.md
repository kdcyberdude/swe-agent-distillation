# Native P32768 with3% admission headroom: closed short screen

Independent [strict CPU closure](closed_audit_wm3_v502_cache.json) passes for
`adk-e2b-qat-native-P32768-wm3-fd4096-20261019-v502-cache`, runtime
`20261019T231232Z-422a25ca`. The GPU worker exits0 without timeout in871.724659s;
its separate CPU closure exits0 without timeout in40.506208s. All923GPU source
pins,21hardware artifacts and original native-work conservation checks pass.

| Metric over the original120s after480s warmup | Result |
| --- | ---: |
| Useful native-step BF16-reference MFU | 46.598934–46.972479% |
| Native-step uncached prefill tokens/s | 93,593.125 |
| Native-step sampled output tokens/s | 15,545.341667 |
| Mean six-board power | 2,904.179498W |
| Integrated six-board energy | 348,501.539742J |
| Aggregate DRAM read/write | 1,823.793536 /639.031151GB/s |
| Aggregate NVML PCIe receive/transmit | 147,130.933437 /72,297.621827nativeKB/s |

Both one-minute useful-MFU intervals remain below50%:46.191748–47.144070%
and46.585938–47.221070%. No full-campaign preemption occurs on any of six
ranks, and measured/full-campaign context and task errors are zero. All768
actor lanes initialize and satisfy the original first-offer audit. The actual
host soft descriptor limit is4096, demand bound2560; the inherited hard limit
is unchanged. The original14K initial compaction state remains byte exact.

The [per-GPU conservation audit](per_gpu_work_wm3_v502_cache.json) reproduces
these native-step rates. The separate completed-call rates in `metrics` are
65,096.783333prefill and5,174.841667generated tokens/s. Their completion-boundary
scope differs; they must not be substituted for native-step throughput.

This is the highest independently valid120s screen so far, above the prior
P16384screen's45.182704–45.636643%. Dynamic trajectories and different query
histories prevent assigning a causal or equivalent-work speedup to admission
headroom. Native watermark guards new waiting/preempted admission; running
growth can consume it. Zero observed preemption does not establish general
preemption freedom. The34prepared executable/helper files remain unchanged.

The [archive verification](complete_evidence_file_manifest_v502_cache.json)
covers every completed and partial attempt, with exact indexed snapshot hashes
and sizes, plus the successful CPU job and its source snapshots. No prior
failure or inference record is discarded.

This dynamic32K-ceiling ADK screen does not establish uniformfull32K occupancy,
600s/all-ten-minute>50%, zero-loss task quality, or equivalent-quality whole-job
time/energy. The original paired-quality result remains inconclusive; no quality
gate or model/arithmetic/sampling/stopping policy changes here.
