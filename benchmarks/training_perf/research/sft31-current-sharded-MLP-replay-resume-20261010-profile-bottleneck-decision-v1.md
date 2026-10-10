The next priority is attention parallelism. The retained complete-update
profile on GPU2 shows 3.181 seconds of source-correlated attention-backward
compute inside a 9.476-second update. Frozen-weight decoding occupies only
0.145 seconds, so the prepared decoded-weight cache stays held for later
composition. This is an instrumented one-update diagnostic, not the required
ten-minute MFU result.

The attention-backward kernel launches 32 blocks of 128 threads, with 226
registers per thread and 67,840 bytes of shared memory. The trace contains 120
such launches. Increasing independent key work is a concrete experiment;
achieved occupancy, its gain and numerical accuracy still need measurement.
Prepare the smallest native common-forward key-split operation screen before
changing training. Split reductions change floating-point order and need their
own numerical evidence.

| Observed scope, rank2 / original batch0 / Adam1 | Seconds |
| --- | ---: |
| Complete productive marker | 9.475914 |
| Tracked non-NCCL compute union | 7.591060 |
| Tracked NCCL residence union | 1.315130 |
| No tracked GPU event | 0.528339 |
| Attention backward, source ancestry | 3.181364 |
| Nested attention gradients, inside that scope | 2.817035 |
| Attention recompute, inside that scope | 0.330409 |
| Frozen input VJP, including decoding | 1.005447 |
| Decoding, inside that scope | 0.144847 |
| Layer-gather NCCL residence, source ancestry | 1.085167 |

Nested scopes and category unions overlap; do not add this table's rows. The
GPU has a tracked event for 94.4% of the marker, which does not establish high
useful MFU or SM occupancy. Host synchronization spans overlap productive GPU
work; only 0.035 seconds of tracked idle overlaps synchronize APIs. Removing
all recorded idle would not explain the much larger gap to 25% useful MFU.
Another 2.144 seconds lacks enclosing target-source ancestry. No GEMM-name
guess is used to assign it to adapters or another component.

In parallel, prepare a continuous learner loop with genuine Adam updates and
at least 600 productive seconds. Useful FLOPs divided by the full continuous
wall interval and the fixed nominal dense-BF16 denominator determines average
MFU. Include communication, optimizer work and normal gaps, and report shorter
window variation. Measure board power over that interval. Current DRAM/PCIe
rates, cross-rank calibrated GPU clocks and dropped events remain unknown.

The profile C0, all-six runtime metadata and source/archive closure passed.
The V2 CPU reader failed on a valid large NCCL identifier; its partial read
bytes are unknown. V3 passed 18 source/synthetic checks and root admission,
then parsed and hashed the retained 235,556,914-byte trace in one successful
pass: 35.536 seconds on CPU44, 207,503,360 bytes peak RSS. No GPU rerun was
needed. All numerical, quality, speedup, sustained and hardware-limit flags
remain held.

Machine-readable decision: `profile-bottleneck-decision-v1.json` under this
same prefix. Full intervals, source joins, launch geometry and evidence pins:
`profile-trace-reader-result-v3.json`. V1/V2 failure evidence is retained.
