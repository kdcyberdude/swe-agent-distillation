# TP2 matched native latency diagnostic (held until root admission)

The independently closed V5 worker passed all16 cases on both GPUs: BF16/FP32, rows1/2/1024 with width5376, eager4/graph4 changing GPU-generated dyadic inputs. Selected native CUSTOM serves rows1/2; PyNccl serves1024 and explicit NCCL controls. Direct access=1 and peer atomics=0 do not predict latency or actor fit.

This worker is an exact declared source inverse over that frozen worker. It retains authority/UUID/library/source/card gates, full GPU correctness checks, producer event/consumer wait, stable graph addresses and joined retirement. Each case additionally executes10warmups and30timed calls in each mode, using epochs8..87 and the same native input closure. Input production and a peer barrier finish before CUDA start events. Exact GPU reference/boolean checks follow the completed end event. Full-vocab/model inputs and CPU operand transport are absent. A Python observer remains around eager dispatch to identify the actual backend; this is a primitive diagnostic.

Each rank records its own30 GPU-event durations. Corresponding durations combine by max; no cross-device timestamp subtraction. Eager and captured graph intervals remain separate, with native/custom/NCCL and BF16/FP32 results separate. `120 * median(rank-max)` is a hypothetical repeated same-shape row-reduction cost, not an actor estimate; other kernels/collectives and overlap are excluded. Optional newly selected backend rejects rather than being forced or promoted.

Limits are unchanged: exclusive physical GPUs0/1 (GPU6 excluded),4 CPUs, one math thread per rank,4GiB host RAM,2GiB GPU memory per card,45s queue wall/30s after native initialization,2MiB artifacts. Per-rank reports remain create-only256KiB; a source fixture checks the fixed timing schema below this cap. The inner deadline is checked for every measurement. Failure retains graph/IPC resources until process exit; original device+peer joins must succeed before retirement.

Root can independently publish `latency-review-v1.json` with `source_review_passed:true`, `blockers:[]`, exact `preparation`, `worker`, `launcher` refs and the complete79-entry `reviewed_source_sha256` map. Then the default-off owned alias reuses the frozen memory-root assembler:

```sh
/usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/grpo31-native-TP2-peer-runtime-readout-resume-20261011-latency-assemble-v1.py --build
```

It rehashes only bounded source, verifies current boot and retained full-hash library/interpreter four-stat identities, and requires the original graphics PID5383 start identity. Root must first independently supply fresh exact graphics-owner evidence (this helper assumes the retained sole graphics process still matches; otherwise keep held). It creates disjoint `latency-root-*` metadata and diagnostic queue manifest with the original launcher. No installed/provider files are edited. The launcher requires all inherited lab/pair lease descriptors, retains native backend switches, creates fresh per-job root evidence and execs the exact torchrun command. Root alone validates/enqueues this manifest after the large diagnostic releases its lab lease; agents issue no authority or live actions.

The source-only proof exercises actual timing/rank summary functions with explicit RAM event/native-call collaborators and the physical default-off entry. Whole prior admission/observer/retirement/failure AST bodies remain unchanged. No actual timing, new native operation, actor model, sampling, quality or whole-cycle gain is earned by preparation. The installed CUSTOM binary's equivalence to local primary C++ source remains unknown.
