# R32 GPU accumulation held operation

This is a source-ready operation screen on physical GPU3 (SM89), with R32 CPU accumulation as control and R32 GPU intermediate accumulation as candidate. The candidate keeps the exact reverse query-chunk/head/replica loop and FP32 add expressions, then stages the three complete accumulators to CPU once before the unchanged original CPU BF16 casts and returned-gradient transfers. It removes per-chunk CPU copies; it retains the final round trip. CPU/GPU add behavior, including subnormals, remains an actual numerical gate.

The source inverse has exactly three candidate seams. The existing eight-operation runner is privately forked for explicit CPU/GPU arms, honest metrics and queue binding. Original R, v8, strict helper, model/training and trace sources remain untouched. The real backward body runs in the tiny proof with symbolic tensors: local and global contribution sequences match, intermediate device choices are checked and the final CPU stage is required. This proof is not actual CUDA installation or numerical eligibility.

The hypothesis comes from current retained complete-update timing and source-level per-chunk copies. Wholetrace DtoH/HtoD event sums are neither phase-attributed nor wire bytes. CPU and correlated GPU unions cannot be subtracted to assert removable time or a speedup.

## Root admission and queue binding

No AP, MF, dispatch or real fixture read was performed by this preparation. Parent must independently review the frozen sources, bind a root source/cost review with `source_review_passed:true`, clone the exact preparation into the AP (only `default_off:false`, `dispatch_allowed:true` and `root_source_admission` are added/changed), and freshly verify all inherited source and retained-reference hashes under the declared cost.

Build a diagnostic manifest using the exact `queue_resources_exact`. Its registry is **preparation.source_sha256 plus the PREP SHA plus the actual AP SHA only**. The queue output is the actual `jobs/<label>/worker`, expanded once from `{output}`. Do not pin an extra independent review into MF; it is bound transitively through AP. Do not pre-create the job directory to fake a runtime receipt.

Before enqueue, load the stdlib worker and call `admission(Path(AP), Path(actual_worker_output), prepared_job=actual_manifest)`. This invokes the real frozen inherited source/reference contract and the same queue/output/source checks; the explicit prepared branch does not claim runtime argv, lease or CUDA eligibility. Root then runs the real queue validator. Runtime omits `prepared_job`, reads real `job.json`, verifies actual argv, and requires inherited physical GPU3 lease/UUID, SM89 and CUBLASNone before framework work. The manifest command is the exact `root_command`; no placeholder may remain after queue expansion.

## Cost and expected artifacts

Eight full operations: local CPU twice/GPU twice, then global CPU twice/GPU twice. Each variant has one unprofiled operation and one profiled operation. All Y/gQ/gK/gV report exact repeat/CPU-pair hashes, unchanged paired floating metrics and reused independent FP32-reference metrics. References are not recomputed. The original masks/scalars/strides, save_on_cpu context, original forward and strict nested gradient scope are shared between arms. No FP64 contractions or format changes.

One CPU/thread, host4GiB, allocator3GiB, board delta4GiB, whole worker90s/queue120s. The original watchdog starts before admission; resource checks and primary/secondary cleanup remain inherited. Worker report <=1MiB, each trace <=16MiB, worker and queue artifacts <=64MiB. Descriptor-sized added GPU accumulators are94,568,448B per case, with one final94,568,448B CPU stage; actual caps include all fixtures/results/workspaces and can reject. Source preparation proof took about0.02s; runtime payload integrity/read budget is separately declared:2,364,215,792B in the worker plus472,842,896B root pre-enqueue reference hashes. No real payload was read here.

Expected `GPU-accum-screen.json`, four `local/global-cpu/gpu-trace.json`, real queue launch/receipt/source archives, strict scope restoration, allocator cleanup and finite metrics. C0 means a completed diagnostic. Old absolute/reference zero-row errors remain held even if CPU/GPU pairs match. No numerical, pilot, performance, MFU, bandwidth, complete-training fit or hardware-limit promotion occurs automatically. Only a passing source/lease/cleanup and actual pair result supports the conditional SM120 follow-up. Training and direct GPU final casts are separate decisions.
