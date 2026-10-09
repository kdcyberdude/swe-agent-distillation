# Held large-SFT complete-update diagnostic

The default-off worker captures original updates 1 and 2 after the original warmup on all six training boards. It reuses the frozen raw-resident owner, original BF16 input VJP, grouped forward reuse, 220 LoRA objects and Adam trajectory. The entire profiler-scope inverse recovers the frozen original candidate source; 15 stdlib checks also execute the actual outer and inner namespace wiring without importing a framework.

The capture encloses forward, backward, gradient validation and clipping, norm all-reduce, Adam, and final synchronization. It adds source-labelled raw BF16 reconstruction, native preparation/forward and FSDP annotations, input geometry and before/after board clock, temperature, power and allocator snapshots. Each rank/update gets a separate trace and scalar companion. No tensor values, new model arithmetic, new FP64 operation or CUDA synchronization are added.

This is a diagnostic, not an unprofiled speed comparison. CPU realtime/monotonic anchors and actual runtime/kernel correlation are available; GPU and cross-rank clock calibration remain unknown. Coverage must be established from the actual trace, and overlapping durations must use interval unions. NCCL duration and declared payload size are not measured PCIe wire bandwidth. Point samples do not establish sustained thermal behavior or a hardware limit.

The source-qualified expected original two-update scope is 18,793 input tokens, 849 target tokens and 2,304,212,030,357,504 useful model-training FLOPs. Actual profiled rows must match that scope before reporting any rate. The six-update useful numerator remains 7,229,557,560,377,344; deregistering dense frozen storage does not shrink model work. Nominal BF16 MFU is a labelled full-allocation proxy; later hardware bounds require actual shapes and precision.

Primary admission requires an independently pinned source review plus the actual completed original6 candidate source/objective/220LoRA/Adam, memory and finite-update gate. Numerical, pilot training quality and broader quality may stay held during this diagnostic. The actual new admitted-plan function must pass before queueing. No plan or manifest is admitted by these files.

Proposed exclusive allocation: GPUs 0–5, CPU 24/math 4, host RAM 208 GiB, board caps 30,720 MiB on 0/1/5 and 22,528 MiB on 2/3/4, allocator reserve 1,024 MiB. Worker alarm 600 s, child hard limit 630 s, controller 700 s, queue 720 s. Twelve traces are individually bounded at 512 MiB, scalar companions at 8 MiB, total retained artifacts at 8 GiB. GPU 6 and unrelated services are excluded. A failed or partial capture remains a failure and cannot support bounds.

A later same-process CUPTI timestamp/CUDA-event sentinel calibration route is separate and held. It will validate the actually loaded CUPTI library and Kineto timestamp mapping; the current packet does not assume that mapping.
