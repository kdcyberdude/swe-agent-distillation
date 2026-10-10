The frozen V1 main renderer reproducibly raises `RecursionError` after the actual `build_route` mutation. The pristine CB main/outer renderers and the new SU outer renderer parse and compile successfully. This is a source-render blocker before model construction. No actual job files were read.

The new closure saves centered `route_main_source`, but that function resolves `worker.route_main_source` through its globals at call time. `worker` is the same sharded MLP route object that `build_route` replaces with the new closure, so the two functions recursively call each other. The outer renderer delegates through the unchanged V4/base chain and succeeds.

Exact execution inputs are `inspect.getsource(original.run)` from `sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py`, then `inspect.getsource(prior.main)` from `sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py`. The original row-only run invokes the main renderer at line 130. The frozen proof constructs the route and checks tensor/controller renders, but misses these late main/outer calls.

The narrow repair is to freeze the legacy renderer dependency chain before publishing the wrappers, then render and compile both exact inputs through the actual post-build run namespace. Keep tensor arithmetic and frozen sources unchanged.

Reproduce with a stdlib-only import of the V1 worker, read its held integration PREP, AST-extract the prior `main` function, call `build_route`, then call `route.main_source(main_source_text)`. The JSON receipt records exact source pins, successful controls, error frames and resource bounds.

CPU42, empty CUDA visibility, math threads 1, 4 GiB address-space cap, 60 second wall bound. Framework, GPU, queue, API, actual-job, payload, archive and trace reads/calls were zero. All qualification remains held; root owns admission.

[Exact pins and reproduction receipt](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-late-render-failure-audit-v1.json)

The cycle is at [new main renderer](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-worker-v1.py:241), [centered dependency lookup](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-attention-centered-BF16-training-resume-20261010-worker-v1.py:58), and [route mutation](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-worker-v1.py:246). The [actual late call](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py:130) follows the completed factory mutation.

Frozen V1 worker SHA256: `61606fff7da6303c01a3448e23070dd7844d39f29f61f8c9dc56d4c405d06a6a`. Frozen proof source SHA256: `b150e4aa520df9027a91b79512bd3be9d108f0650bf6262aae04e652fa446137`. The JSON contains all eleven source/PREP pins.
