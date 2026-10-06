# Empirical stock P2P baseline

**The stock baseline was measured; patched-driver value remains unverified.** ROOT ran the bounded batch in 13.6383 seconds after the sixth update/export/fresh-resume cycle and naturally closed its exact lease. All six project GPUs participated in the synthetic controls; GPU 6 was excluded. This investigator only parsed saved results.

## Direct pair samples

| Pair | CUDA direct peer access | Correctness | Stock fallback uni GB/s | Stock fallback bidirectional GB/s | Stock fallback GPU latency µs |
|---|---|---|---|---|---|
| 0/1 5090 same | unsupported both ways | waived(exit2), no pass | 23.90 / 23.93 | 35.62 / 35.74 | 14.31 / 14.45 |
| 3/4 4090 same | unsupported both ways | waived(exit2), no pass | 22.21 / 22.36 | 40.25 / 40.09 | 13.68 / 13.23 |
| 0/3 5090/4090 mixed | unsupported both ways | waived(exit2), no pass | 22.90 / 22.91 | 38.57 / 38.62 | 14.25 / 14.55 |

Both peer directions are unsupported for the 5090 PHB pair, 4090 PHB pair and mixed NODE pair. The sample explicitly falls back to ordinary copies. Its “P2P=Enabled” matrices therefore contain fallback measurements; they do not demonstrate direct P2P. Diagonal device-memory bandwidth is excluded from this table. The official sample warns that its performance readings vary with GPU Boost.

## Six-rank stock NCCL controls

Both default and `NCCL_P2P_DISABLE=1` controls passed all 1,008 combined rank/pattern checks across BF16 all-reduce, all-gather and reduce-scatter. Each arm logged 24 selected `SHM/direct/direct` connections and no selected P2P connection. Network-plugin initialization and channel names alone are not proof of the collective data transport. Per-operation algorithm/protocol was not logged.

Versions: PyTorch 2.13.0+cu130, PyTorch CUDA 13.0, NCCL 2.29.7 (the log build identifies cuda13.2). Full child elapsed including import/torchrun was 5.7252 s default and 5.4805 s disabled. Worker startup ranged 1.0273–1.0966 s default and 0.8315–0.9208 s disabled; worker wall was 2.2241 s and 2.0008 s. These are separate from collective timings.

The table uses the median of five per-repetition worst-rank timers. Requested bytes are rounded to a BF16 shard for six ranks; the smallest requested 4-byte case actually carries 12 global bytes. Fill, barrier, correctness validation and final report gathering are outside the collective timers.

| Actual global bytes | Operation | Default median ms | Disabled median ms | Default range ms | Disabled range ms |
|---:|---|---:|---:|---|---|
| 12 | all_reduce | 0.0366 | 0.0361 | 0.0333–0.0407 | 0.0338–0.0439 |
| 12 | all_gather_into_tensor | 0.0373 | 0.0347 | 0.0337–0.0397 | 0.0340–0.0410 |
| 12 | reduce_scatter_tensor | 0.0352 | 0.0361 | 0.0333–0.0409 | 0.0321–0.0445 |
| 65532 | all_reduce | 0.0568 | 0.0675 | 0.0563–0.0607 | 0.0572–0.0836 |
| 65532 | all_gather_into_tensor | 0.0395 | 0.0437 | 0.0393–0.0423 | 0.0416–0.0452 |
| 65532 | reduce_scatter_tensor | 0.0423 | 0.0431 | 0.0405–0.0447 | 0.0422–0.0446 |
| 4194300 | all_reduce | 0.7168 | 0.7929 | 0.7156–0.7240 | 0.7919–0.7953 |
| 4194300 | all_gather_into_tensor | 1.0981 | 1.1400 | 1.0910–1.2082 | 1.1297–1.2327 |
| 4194300 | reduce_scatter_tensor | 0.4645 | 0.4572 | 0.4628–0.5013 | 0.4534–0.4850 |
| 67108860 | all_reduce | 12.5428 | 12.4543 | 12.3804–38.2627 | 11.3096–37.6977 |
| 67108860 | all_gather_into_tensor | 18.0933 | 17.0954 | 17.6356–44.3842 | 17.0356–47.8157 |
| 67108860 | reduce_scatter_tensor | 6.4425 | 5.9712 | 6.4255–36.7975 | 5.9488–40.1543 |

Only one default-then-disabled batch was run. Large cases include 36–48 ms outliers. Both arms use the same stock SHM path, so timing differences establish no patched-driver speedup. The synthetic check does not qualify original model gradients, optimizer state, export/resume or the 50% full-cycle target.

## Next discriminator

Load the exact 595 P2P-only candidate during an approved global maintenance window, repeat these same tests and controls, then return to stock for the smallest repeat that separates transport gains from startup/thermal variation. A successful offline module build is preparation; empirical patch correctness and value require the module actually loaded. Mixed 5090/4090 support remains unqualified for this 595 candidate.

[Full source-bound empirical receipt](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_actual_stock_empirical_readout_v1.json) (SHA256 `43950524197017d83df38233df1876630efaf88787a6ae9aacc817356a57ad0b`). Original ROOT launch, all case outputs and terminal/lease proofs are pinned there. [Compatibility and matched-workload plan](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_compatibility_and_empirical_plan_v1.md).
