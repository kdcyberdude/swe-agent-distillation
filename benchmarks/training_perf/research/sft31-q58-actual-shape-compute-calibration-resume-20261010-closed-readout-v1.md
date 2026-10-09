The actual GPU3 q58 calibration closed C0 in 7.895s (5.146s worker). Original BF16 `[1024,8192] @ [8192,5376]` used the retained native incoming gradient and W. Captured replay, warmup repeat and all three batch outputs were finite and byte exact. Flags restored; allocator 0→0; peak allocator 311,309,824 B. No new reference or FP64 contractions ran.

| Batch | Calls | Event ms/call | TFLOP/s | Nominal shape fraction | Board counter J |
|---|---:|---:|---:|---:|---:|
| 1 | 1344 | 0.648964 | 138.982 | 84.13% | 384.434 |
| 2 | 1344 | 0.656764 | 137.331 | 83.13% | 392.230 |
| 3 | 1344 | 0.657869 | 137.101 | 82.99% | 397.432 |

The 4,032 timed calls spanned 2.639074s of CUDA-event intervals, yielding 137.800 TFLOP/s weighted. The 165.2 TFLOP/s denominator is a nominal dense-BF16 shape reference. These fractions are not whole-training useful MFU or an attainable hardware ceiling. Event intervals include any stream gaps; host enqueue/wait spans cannot attribute GPU idle.

Board counter energy spans outside-event snapshots and includes overhead. Logical byte rates (176.1–178.5 GB/s) count source gO/W/output bytes and do not measure DRAM bandwidth. Clock samples fell 2595→2505 MHz while temperature rose 52→68°C; these snapshots do not establish throttling or a sustainable limit.

All numerical, training-quality and performance promotion flags remain false. No two-hour stability, tokens/s, full-job speedup or equivalent-quality result is supplied by this probe. Capture CUBLAS configuration remains unknown; replay admission required None. Root's raw-only counterpart quality localization remains the next independent decision.

Evidence: [q58-shape-calibration.json](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_q58_actual_shape_compute_calibration_resume_20261010_v1/worker/q58-shape-calibration.json), [outer receipt](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_q58_actual_shape_compute_calibration_resume_20261010_v1/receipt.json), [machine-readable readout](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-q58-actual-shape-compute-calibration-resume-20261010-closed-readout-v1.json).
