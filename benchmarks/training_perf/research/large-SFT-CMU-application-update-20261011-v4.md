# Applying the CMU lecture after the six-rank profile

Evidence cutoff: 11 October 2026, 00:02:52 IST. The [full lecture study](large-SFT-megakernel-CMU-lecture-20261010-v1.md) retains all page locators. The [previous update](large-SFT-CMU-application-update-20261010-v3.md) preserves its earlier cutoff.

The lecture's useful mechanism is to dispatch a consumer tile when its required producer tiles are complete. For our learner, use it to shorten the distributed dependency path while preserving efficient matrix products. Input readiness, storage retirement and sufficient execution resources are separate conditions. Full-row softmax and backward-delta fan-in cannot be bypassed; a buffer cannot be overwritten while a transfer, VJP or stream consumer still uses it. Persistent waiting consumers can prevent producers from becoming resident. [CMU lecture, pages13–18 and25](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf#page=13).

## What the actual current profile resolves

The original-six ReadyV4 diagnostic capture completed successfully. [Actual runtime5](sft31-current-combined-route-profile-resume-20261010-diagnostic-runtime-closure-v5.json) closes six real Adam updates, the unchanged corpus/checkpoint/objective, all device identities,827 raw gathers/413 async gathers/1654 protocol joins/4900 native input VJPs across warm/reset plus six updates, and cleanup. [Source5](sft31-current-combined-route-profile-resume-20261010-diagnostic-source-closure-v5.json) reuses the already successful source3 current/archive verification: this invocation reads zero archive bytes. The earlier output-cap and nonexistent-metadata-counter failures remain retained; neither caused a training rerun.

The [independent actual decoder result](sft31-current-combined-route-profile-resume-20261010-reader-result-v3.json) now validates all six complete raw trace sizes/hashes and actual CUDA calibration/correlation. Production raw traces were each read once; all decoder logical reads total2,364,131,378 bytes. CPU wrappers are not counted as device activity. The complete host update brackets include final device synchronization; every captured device interval lies within its corresponding bracket. The profile covers Adam1 only, and its instrumentation changes timing.

The following seconds are mutually exclusive cells. Rows cover approximately6.47s completed updates. “Other” includes unclassified device work, copies, memsets, unknown communication and small additional overlaps. These cells do not measure physical bandwidth.

| Rank / card | Compute alone | Compute + raw P2P | Compute + FSDP | Raw P2P alone | FSDP alone | Device idle | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 / 5090 | 1.956 | 0.587 | 0.072 | 0.613 | 1.138 | 1.828 | 0.277 |
| 1 / 5090 | 2.677 | 0.602 | 0.130 | 0.603 | 0.825 | 1.275 | 0.359 |
| 2 / 4090 | 3.987 | 0.519 | 0.008 | 0.576 | 0.029 | 0.775 | 0.579 |
| 3 / 4090 | 2.652 | 0.597 | 0.084 | 0.600 | 0.701 | 1.432 | 0.402 |
| 4 / 4090 | 3.356 | 0.615 | 0.208 | 0.572 | 0.198 | 1.018 | 0.503 |
| 5 / 5090 | 2.068 | 0.589 | 0.088 | 0.609 | 1.039 | 1.782 | 0.292 |

GPU2 has the largest update bracket,6.472732s, and4.512934s of attributed compute including overlap. Its raw-P2P-alone cell is0.576327s, FSDP-alone0.029052s and device-idle0.775254s. Faster5090s instead have approximately0.825–1.138s of FSDP-alone residence. This pattern, together with the unchanged heterogeneous card capacities and example assignment, is consistent with late-rank compute/load imbalance. Collective residence includes waiting; the report does not yet prove each collective's arrival cause or wire transfer rate.

On GPU2, attention backward and forward device-family unions are0.546988s and0.471526s. Native frozen forward work during backward has gate-family0.393437s, other-projection0.478458s and down-family0.185778s. BF16 reconstruction for other projections alone is0.145077s. Family unions can overlap and must not be added into a predicted saving. Approximately0.506213s of the unclassified source family remains unknown.

## Revised priorities

1. Prepare hardware-aware whole-example reassignment within each unchanged global batch. Preserve supervised-token normalization, every example and Adam order. The separate token-linear source estimate of1.15× is a hypothesis, not a measured result; attention geometry, collective arrival and fit can change it.
2. Reduce repeated frozen forward computation while preserving native input VJPs. The gate/up replay cache already has a separate short provisional screen. A broader replay policy needs its own activation/lifetime/fit argument; do not credit existing supervised-only vocabulary projection as a new saving.
3. Keep backward two-slot direct-P2P prefetch available as an independent communication candidate. GPU2's P2P-alone cell is only about8.9% of this diagnostic bracket; eliminating it alone cannot establish the25% milestone. It may help alongside compute changes, but gains cannot be compounded without a matched combined measurement.
4. Treat [one-layer exact decoded BF16 VJP-weight reuse](sft31-current-decoded-VJP-weight-layer-cache-resume-20261010-design-v1.md) as a bounded secondary candidate. The source rebuilds weights for repeated native VJPs. Reuse can preserve represented bytes and native matmul, but the largest-layer dense cache alone needs1,067,974,656 bytes before temporaries, activations and workspace. Retire only after actual consumer joins; retain on failed joins.

A complete persistent megakernel still needs evidence that its scheduling, scratch and register costs beat this hybrid pipeline on both SM89 and SM120. The lecture's Hopper/NVLink serving examples do not establish attainable RTX training MFU. PCIe root-fabric traversal does not imply CPU-RAM payload staging; retain GPU-direct communication and distinct readiness/retirement events.

The current continuous result remains17.318% useful MFU over600.220 productive seconds with97 Adam updates. Duration/accounting are verified; numerical, pilot and broader quality and comparable gain remain held.25% requires about1.444× throughput, or30.727% less elapsed cost at unchanged useful work and nominal peak. No new training gain, sustained MFU, DRAM/PCIe bandwidth, quality result or hardware limit is promoted by this profile.

[Active plan](../PLAN.md) · [Progress dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html) · [Machine-readable dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.json). The optimization goal remains active.
