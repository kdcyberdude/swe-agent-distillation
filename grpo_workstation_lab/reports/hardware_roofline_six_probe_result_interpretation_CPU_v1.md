# Interpreting the fixed-six hardware probe

Prepared from sealed source and saved hardware metadata. No empirical probe result is present in this note.

| Reported quantity | Compute it from | Interpretation |
| --- | --- | --- |
| Per-card GEMM rate | `2*M*N*K / median(CUDA_event_seconds)` | Dense synthetic matrix throughput in the configured BF16/FP32-accumulation mode. |
| Clock-dependent reference rate | `512*SM_count*phase_SM_clock_Hz` | Conditional dense BF16 arithmetic roof; use the clock samples for that phase, not datasheet boost. |
| Per-card copy rate | Work bytes / median CUDA event time | Device-call interval; H2D/D2H use payload bytes, devicecopy uses logical read-plus-write bytes. |
| Controlled all-six rate | Sum six work payloads / `(latest_end_monotonic-earliest_start_monotonic)` per trial | Shared host interval, including launch skew and completion wait. Gloo barriers are excluded. |
| Host completion time | Enqueue to event completion | Includes host/dispatch overhead; distinct from CUDA event time. |

Keep the large8192-square GEMM separate from the two1024-row MLP VJP orientations. A high large-GEMM rate does not establish attention, small-tail, Marlin dequantization or workload-shaped performance. The native W4 forward is not measured by this BF16 benchmark.

ROOT's passive clock observer should bind actual timestamped samples to each trial's UTC/time_ns/monotonic interval. Report sample count, maximum and mean, and preserve gaps. The mean of sparse samples is not an exact continuous-time phase average. A rate/reference ratio above1 requires checking clock scope, operation convention, instruction mode and timers; nominal boost is already below the saved live clocks. Firmware-reported maximum clocks are a conditional configuration envelope, not sustained frequency or an immutable hardware limit.

For simultaneous H2D and D2H, use the saved common-host trial intervals. Do not sum per-card median rates: trials have different durations, and the PCIe/root-complex/host-memory cut is shared. All six selected links are Gen4x16 here, including5090s. Payload throughput must be below an applicable negotiated-link/cut envelope after overhead, but the narrowest shared cut remains an empirical input.

Devicecopy's `2*N` numerator is a logical read/write model. It is not a counter-measured amount of GDDR traffic; caches, copy engines, internal traffic and data pattern remain relevant. Repeated512MiB buffers exceed the selected devices' L2, while the actual model's access/reuse pattern differs. Pinned copies are an optimistic transfer reference for model paths that use pageable blocking transfers.

Use attained rates as **calibrated estimates for these shapes, flags, clock/power settings and contention conditions**. They are not a universal theoretical ceiling, a guaranteed100% target, an attention/FSDP measurement, or a complete-cycle speed claim. Apply them to the exact source operation ledger and dependency graph, with cold setup, replays, CPU drains, NCCL, export and fresh restore priced separately. Preserve the complete training timer and raw-gradient/state gates when accepting an optimization.

Sources: [fixed-six preparation](hardware_roofline_microbench_six_v1_CPU_preparation.json), [actual hardware inventory](ROOT_hardware_roofline_passive_inventory_v1.json), [actual-host clock plan](hardware_roofline_actual_host_clock_and_calibration_plan_CPU_v1.json), [NVIDIA architecture rates](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), [Roofline paper](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf).
