# Strict attention head-parallelism screen

The actual SM89 screen closed C0 at03:09:53 IST in10.625s. All38 source/AP/MF/command/UUID/lease joins and four independently recomputed trace summaries pass. Eight full operations completed; flags/classes restored, allocator peak2,131,274,240B returned to0. The original forward code and private-only namespaces were verified.

| Retained shape | Strict4 backward | Private32 backward | Backward kernel sum4→32 | Actual launch |
| --- | ---: | ---: | ---: | --- |
| localD256 |414.103ms |78.059ms |350.253→45.041ms |16calls×4blocks→2calls×32blocks |
| globalD512 |729.652ms |119.968ms |678.853→87.077ms |16calls×4blocks→2calls×32blocks |

These ordered instrumented backward spans improve about5.3×/6.1×. Kernel sums improve about7.8×. They are operation diagnostics, not qualified whole-training speed/MFU or a hardware limit. GPU transfer event counts fall73→31; counts do not measure bytes or bandwidth. The board counters include profiler/observer/idle overhead. All recorded clocks before profiling were2745MHz; sustained clocks/thermals remain unknown.

All native/candidate repeats are exact. LocalY/gQ/gK/gV pairs are exact; globalY/gQ pairs are exact. GlobalgK/gV relativeL2 changes1.22645e-5/1.42258e-5 after GQA regrouping, failing the old residency1e-6 pair diagnostic. This is an arithmetic change, not a certified regression or a numerical pass. Retained FP32 absolute/zero-row failures persist: SM89gQ has18local zero-row failures and22global zero-row failures plus6nonzero failing rows. This differs from the earlierSM120 cohort; do not substitute its five-row count.

The next source design keeps separate global4Qhead gradient contributions using independent detached FP32KV replicas, then accumulates partials in the original reverse CPU order while keeping32Q launchwidth. Source does not guarantee identical CUDA rounding; screen actual same-input repeats/pairs, resources and costs first. Original forward, masks, scales, dtype boundaries and complete quality gates stay preserved. The independent CPU higher-accuracy selected-row plan uses captured-native values in a separate cohort; strict-output row IDs were not exported and remain unknown.

The failed first launch is retained: resolving the venv executable symlink chose the base interpreter, and the actualTorchbuild guard stopped before attention/CUDA operations. V2 changes only manifestlabel/interpreter; exact worker/AP/review/registry/caps remain unchanged. A CPU-only correct-build check passed with CUDA uninitialized.

No training, new reference contractions or FP64 work ran. Absolute numerical, pilot, broader quality, controlled performance and hardware-limit qualification remain held. Current qualified complete-loopMFU remains5.3364%.
