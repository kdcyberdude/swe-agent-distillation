# Six-card VRAM copy attained reference

The [closed ROOT calibration](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/HARDWAREVRAMCOPY6V1/root_actual_calibration_closed_v1.json) passed all six final copy comparisons and naturally ended its exact lease. This is a device-copy reference; no model payloads or optimizer steps were used.

| Physical card | GPU | Median payload GB/s | Median logical read+write GB/s | Median64-copy trial ms |
|---|---|---:|---:|---:|
| 0 | RTX 5090 | 764.847 | 1529.694 | 44.924 |
| 1 | RTX 5090 | 763.903 | 1527.806 | 44.979 |
| 2 | RTX 4090 | 459.621 | 919.241 | 74.757 |
| 3 | RTX 4090 | 459.537 | 919.074 | 74.770 |
| 4 | RTX 4090 | 459.465 | 918.930 | 74.782 |
| 5 | RTX 5090 | 763.609 | 1527.218 | 44.996 |

Each card used two distinct512MiB uint8 buffers, four warmup copies and ten CUDA-event trials of64 copies. Each trial copies32GiB payload; the logical read+write numerator is64GiB. Thus payload bandwidth is exactly half the logical read+write label. Timed events exclude setup/warmup/final equality. All cards reported **1.501953GiB** Torch peak reservation.

The prior [architecture input](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_roofline_training_speed_ceiling_CPU_inputs_v1.json) uses nominal **1792GB/s RTX5090 /1008GB/s RTX4090** memory-interface figures. The [NVIDIA Ada primary specification](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) confirms1008GB/s. Blackwell PDF re-fetch failed;1792 remains the previously sealed assumption. The [official5090 page](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) confirms32GB GDDR7/512-bit, but its retrieved text omits bandwidth.

**Interpretation:** logical copy bytes are not hardware DRAM traffic. Cache reuse, L2/DRAM byte counts and copy-engine mapping remain unmeasured. These attained rates do not establish absolute ceilings, fractions of true peak, MFU, SM occupancy or whole-cycle minimum time. No common six-card finish interval was recorded, so medians are per-card references.

There are13 saved passive clock queries;5 lie wholly after common START and before natural terminal. Per-rank trial host boundaries are absent. Queries can include post-trial time; no phase-contained average clock or clock-normalized performance is inferred.

## Next preparation change

The separately [closed assigned-six preparation](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/SHAREDFROZENASSIGNEDSIXPREP1/root_actual_component_closed_v1.json) took102.268s: dense branches49.36–51.26s, packed branches19.21–21.06s, then34.889s to hash all890 sealed ranges. These are labeled stage clocks, not isolated decompression/DRAM counters.

Follow the [source assessment](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_assigned_six_GPU_dense_and_parallel_hash_source_analysis_v1.md): **parallel post-seal SHA first**, using six parent-owned threads over disjoint original ranges. Register views serially, join every branch/error, release all borrowed owners before close/READY, and retain the same complete890 digest/descriptor/owner/seal proof. No gain is measured yet.

Then qualify original-library GPU dense decompression separately. It adds16.474GB compressed H2D and58.573GB dense D2H; original CPU copy/two hashes remain. Preserve BF16 operation boundaries and native packed work. Exact all890 bytes, signed-zero/backend behavior, lifetime and host/card peaks must pass before training promotion. The new copy reference supplies a useful calibration datum; it cannot predict that pipeline’s elapsed gain.

Exact metadata hashes, arithmetic and scope are in the [JSON](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_hardware_VRAM_copy_actual_reference_v1.json).
