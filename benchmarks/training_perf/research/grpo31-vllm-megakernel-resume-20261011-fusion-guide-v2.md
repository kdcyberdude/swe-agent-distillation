# V2 operation PREP — ready for root admission

Only new v2 files changed. Frozen `fusion-norms-v1.cu` SHA256 aab74e3e03d6eea3bf0cbb260693df6e97218f977b0ce8bb138156a7880f0ebf is unchanged. No GPU, compilation, admission, queue or lease operation occurred.

`fusion-candidate-v2.py` replaces distinct-start-pointer checking with pairwise byte-range disjointness over all six contiguous operands. Touching adjacent ranges remain valid; same-pointer and differently-offset overlapping views are rejected. CPU mocks cover aligned16-byte overlap, near-tail overlap, duplicate pointers and a later operand overlap. Whole-source inverse restores v1 exactly.

`fusion-probe-v2.py` raises host RSS watchdog and declared queue RAM cap to4GiB, retaining4GiB GPU allocator cap,180s total limit and90s compiler timeout. Root must set the actual process-tree/queue RAM cap to4GiB; metadata alone does not configure a queue. The CUDA kernel, represented inputs, native control and predeclared numerical criteria are unchanged.

The existing eager AB/BA200-call samples remain, explicitly labeled as including host-enqueued gaps. New `fusion-graphs-v2.py` separately captures native and candidate operation graphs, each with its own private pool and original static output buffers. Each side has two side-stream warmups with explicit current/capture-stream ordering,200 operations per captured replay, two replay warmups, six alternating CUDA-event samples, and output equality with its own eager result. All outstanding work synchronizes before graph reset and pool release in finally. The static inputs/outputs and expected output copies remain alive throughout capture/replay/retirement.

The native graph still contains **three explicit native calls per operation**. Installed actor add+norm fusion may reduce its real chain to two calls; actual actor coverage remains held. Matched operation graph timing is not real actor latency or whole-cycle gain.

Root entrypoint:

```
timeout --signal=TERM --kill-after=5s 180s taskset -c 43 benchmarks/.venv/bin/python benchmarks/training_perf/research/grpo31-vllm-megakernel-resume-20261011-fusion-probe-v2.py --run --gpu-uuid GPU-ROOT-ASSIGNED --build-output /ABSOLUTE/ROOT-OWNED-FRESH.so
```

Export that exact CUDA_VISIBLE_DEVICES UUID before startup and reserve one root-admitted GPU4/5 after small-attention work. Retain binary/stdout/stderr/exit status. CPU PREP proof passes: whole-source candidate inverse, exact allowlisted probe changes, unchanged kernel hash, four negative overlap tests plus adjacent acceptance, source parsing and default-off gates. Graph compilation/capture correctness and runtime performance remain pending root execution.
