# Audited combined private-cache/P16384 screen

GPU520 exits0 after890.68seconds. Independent CPU523 exits0 after138.17seconds, verifying877source pins,21same-window hardware artifacts, all-six native work totals, all129unchanged cache inputs and256unchanged Git seed files. All1681attempts/3362snapshots, including partial attempts, are retained. The complete matched-window query-bin conservation readout also passes.

| Metric | Same120second post480warmup interval |
| --- | ---: |
| Useful MFU lower–upper |42.8788–43.4538%|
| Native-step uncached prefill |83,856.29tokens/s|
| Native-step sampled output |15,992.58tokens/s|
| Completed-call prefill/output |58,013.12/5,596.90tokens/s|
| Aggregate board power/energy |2,795.64W/335,476.77J|
| DRAM read/write |1,817.18/613.77GB/s|
| Measured context/task failures |0/0|

The14Kadaptive state is unchanged after614campaign summaries;215summaries complete during measurement. No campaign context/task errors occur. Both minute windows fall below50%, at43.95–45.44% and41.35–41.93%. Prompt lengths754–29464under32768do not establish uniform useful full32K occupancy.

This candidate is retained without promotion. The independently audited native P16384 control remains the best short screen at45.1827–45.6366%,89.1Kprefill/16.3Ksampled tokens/s,2.893kW and1879.52/635.69GB/s DRAM read/write. The isolated CPU setup savings do not establish a loaded performance gain. Whole-job time890.68seconds exceeds the native control862.65seconds; neither time nor power here is matched equivalent-quality evidence.

Host use averages23.07/26cores with no throttling,189.68GiB observed peak memory, no OOM events and no page scans. Some-I/O pressure8.33% exceeds the native control4.56%; different dynamic trajectories prevent causal attribution. The conserved query mix is also different: GPU4large-query useful-work share drops from75.21% to57.33%, while GPU3rises65.13% to81.17%. CPU interval unions overlap and are not GPU phase-time fractions.

The source-pinned original QAT/BF16/nativeMTP4 standard verifier/M32/local2D/guardedq5 model recipe, native P16384 budget, task/prompt/tool/sampling/stopping/cap policies,32Kceiling and all numerical/quality/disk/resource guards remain. Only the previously qualified private pack-free PAX input-cache composition is added. CPU511/512/513/519setup/preload gates remain valid; they do not establish task accuracy. Sustained600seconds/all-ten-minute>50%, useful full32K work, zero-loss task quality and equivalent-quality whole-job energy/time remain unverified.

Authoritative receipts are `closed_audit_v521.json`, `per_gpu_work_v522.json`, `query_mix_v523/query_mix.json`, `cache_verification_after_run.json`, GPU/CPU receipts and the retained inference-record directory. The initial provisional scalar receipt is preserved unchanged.
