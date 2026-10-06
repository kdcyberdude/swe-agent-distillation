# CURRENT eight-stream selected GPU activity and cost

Saved sensor samples only. All-six update reservation is separate from sensor-estimated energy.

| GPU type | Cards | Registered card-hours | Approximate sampled device energy (kWh) |
|---|---:|---:|---:|
| RTX5090 | 3 | 1.55729949 | 0.272991 |
| RTX4090 | 3 | 1.55729949 | 0.269689 |

Samples: 833; midpoint integration span: 1753.834s.
Sampling starts 110.967s after the registered update lease, and 219.161s after the conservative preceding handoff start. Startup/tail energy is not extrapolated.

Approximate trapezoid of sampled device power.draw at query midpoints. Not a meter/device energy counter, not whole-host energy. Linear interpolation and sparse/missing/gapped data have unquantified error. No startup/tail extrapolation.

NVML GPU busy activity percentage, not SM occupancy, tensor-core peak efficiency, FLOP utilization or a power/thermal bottleneck proof.

Sensor-sampled device memory.used highwater only, not Torch allocated/reserved peak or fullmodel capacity proof.

No backward phase is assigned to sensor samples: actual per-rank duration exists, but a timestamp boundary does not. No fullcycle physical optimum, optimized32k, production or quality claim.

[Exact JSON ledger](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_CURRENT_eight_selected_GPU_activity_cost_CPU_v1.json)
