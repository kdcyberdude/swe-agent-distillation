# Large GRPO v5 writer boundary

The preserved actor has no legal next-token or next-batch dispatch edge while the synchronous journal callback blocks. Its actual imported staged runner calls postprocess_sampled, then capture_postprocess, before returning sample_tokens. The installed wrapper validates D2H/live token state, writes the exact triplet, fsyncs, acknowledges the action and requires no pending records before return. The original tap forbids async scheduling, speculation, DBO and microbatching; this actor is PP1/TP1/max-seqs1.

Scheduled forward → native sample/CURRENT raw capture → AsyncOutput D2H → postprocess_sampled → original worker capture → CURRENT live-state checks → triplet write/fsync → action ack → committed-worker guard → runner return → scheduler update/next step.

Already-enqueued CUDA activity could overlap part of CPU persistence. Actual GPU idle intervals are unknown. Reported completed-request persistence totals are 373.462640220s, from 59 ACTING requests and 65,597 actions, within a failed 1810.332914902s attempt; these are counters, not a measured critical-path share or speedup bound. CURRENT logit copies/scoring and per-action manifest hashing sit outside these counters. No genuine learner update or qualified complete cycle exists.

A 103,186-byte manifest is hashed per sampled action, suggesting 6,768,692,042 logical repeated hash-input bytes; the exact total is in JSON. A stat-only cache was rejected: one same-size mutation retained identical inode/size/mtime/ctime yet changed the content SHA and returned stale cached evidence. The candidate is unintegrated; all live content hashes remain original.

Next bounded decision: collect correlated CPU and CUDA timestamps on the next independently required eligible original actor request, limited to 64 committed actions or 30 seconds and 256 MiB. Trace the fsync-before-ack spans and actual per-GPU kernel/copy intervals, without adding synchronization, requests or changing durability. A timestamp-only source inverse, profiler overhead/capability check and root admission are still required. Run outside the full-six performance comparison; this is diagnostic evidence.

Sources: [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), [Post-Collection Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html).

Machine-readable source/import joins, exact collision witness and protected qualification: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/grpo31-v5-writer-dependency-timestamp-decision-resume-20261009-v1.json`.
