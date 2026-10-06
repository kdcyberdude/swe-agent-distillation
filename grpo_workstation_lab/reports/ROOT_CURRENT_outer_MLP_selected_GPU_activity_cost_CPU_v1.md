# CURRENT outer-MLP selected GPU activity and cost

Final saved sensor samples only. Registered update reservation, sampled sensor energy and complete-cycle elapsed are separate.

| GPU type | Cards | Registered update card-hours | Approximate sampled device energy (kWh) |
|---|---:|---:|---:|
| RTX5090 | 3 | 1.52764318 | 0.226068 |
| RTX4090 | 3 | 1.52764318 | 0.217725 |

Samples: 273; midpoint integration span: 1388.635s.
Sampling starts 428.488s after the registered update lease and 577.407s after the exact pre-recipe anchor (2026-10-05T22:44:13.541506+00:00). Startup/tail energy is not extrapolated.

Approximate trapezoid of sampled device power.draw at query midpoints. Not a meter/device energy counter, not whole-host energy. Linear interpolation and sparse/missing/gapped data have unquantified error. No startup/tail extrapolation.

GPU5 sampled device power may include its existing display workload/baseline. No subtraction or isolation is claimed.

NVML GPU busy activity percentage, not SM occupancy, tensor-core peak efficiency, FLOP utilization or a power/thermal bottleneck proof.

Sensor-sampled device memory.used highwater only, not Torch allocated/reserved peak or fullmodel capacity proof.

Per-rank backward durations are saved metadata. No timestamped backward start is inferred or sensor sample assigned to that phase. Card-hours cover only this update lease; fresh/whole-cycle elapsed belongs to the separate qualifier.

[Exact JSON ledger](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_CURRENT_outer_MLP_selected_GPU_activity_cost_CPU_v1.json)
