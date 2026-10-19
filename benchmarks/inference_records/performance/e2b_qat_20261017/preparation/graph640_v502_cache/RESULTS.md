# Invalid graph640 screen: actor initialization failed

The GPU job exits 1 after 840.08 seconds without a queue timeout. EMFILE while
copying per-episode configuration prevents 125 lanes from initializing in the
first 0.162 seconds, before warm-up. The inherited host soft descriptor limit is
1,024. The reduced actor cohort invalidates a controlled graph comparison.

| Recorded 120-second diagnostic | Value |
| --- | ---: |
| Useful MFU boundary estimates |40.5402–40.7800%|
| Uncached prefill tokens/s |76,061.375|
| Sampled output tokens/s |16,113.392|
| Mean six-board power |2,760.894 W|
| Integrated six-board energy |331,307.264 J|
| DRAM read/write |1,845.605/567.441 GB/s|

Independent failed-run CPU closure exits 0 in 10.68 seconds. It verifies 859 GPU
source pins, 21 hardware artifacts, native measured-work conservation, and the
retained live startup prefix. All 1,723 attempts are indexed; 3,155 snapshots preserve
completed/partial evidence, while the startup diagnostic records the 125 empty
initialization directories. No runtime is deleted. The separate successful-run
audit remains unchanged and is not used to qualify this campaign.

Independent archival verification checks 34,804 payloads/1.68 GB against snapshot
manifest hashes and sizes, inventorying 38,744 retained files across episode
snapshots, run metadata and the CPU closure archive. See
[failure audit](closed_failure_audit_graph640_v502_cache.json),
[payload inventory](failure_evidence_file_manifest.json), and
[initialization diagnosis](descriptor_exhaustion_diagnostic.json).
The [attempt coverage check](failure_attempt_coverage.json) accounts for all
1,598 nonempty attempts plus the 125 empty initialization attempts, with none missing.

The [bounded host descriptor wrapper](../fd_admission_v502_cache/README.md) passes
four CPU regressions. A [corrected screen](../graph640_fd4096_v502_cache/README.md)
preserves all 34 model/actor/helper files and original graph, numerical, workload,
memory and quality guards, with only per-job host descriptor admission and fresh
namespaces. It was queued after this failed evidence was committed and independently verified.
The original slower GPU-ngram 640 failure remains retained. This invalid screen
establishes neither a graph slowdown nor a performance/quality milestone.
