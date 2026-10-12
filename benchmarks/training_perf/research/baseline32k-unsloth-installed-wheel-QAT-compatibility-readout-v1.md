# Installed Unsloth QAT compatibility

The actual rebuilt2026.10.3 wheel establishes the immediate route: run the unchanged E2B4096/rank32 stock reference first. Its101-package installation and the original TRL repair passed. One prior genuine update is retained;100-step speed/convergence is still the next measurement.

The present environment cannot use the packed31B QAT loader: its conversion hook requires Transformers5.8 or later and compressed-tensors, while the reference has5.5 and noCT. Generic CT loading also needs that library and may materialize dense weights. Existing checkpoint bytes do not establish training memory.

The same installed wheel contains a later exact packed INT route: original integer words/scales stay stored, eligible Linears decode per use, and NF4 is an explicit alternative. This is more specific than a blanket unsupported claim. A separate pinned dependency cohort plus actual module/shape/autograd/sharding tests is required; the referenced `compressed_tensors_int4.py` has not yet been exported or qualified.

For a nearer large32K loader candidate, the originalBF16 two-shard checkpoint is already cached. A single process can use the stock `unsloth_balanced` planner or an explicit CUDA-only map with capped budgets. Automatic placement under a distributed launch instead pins the whole model to each localrank; it does not shard the frozen base. Actual generation/backward/update still needs qualification. ThisBF16 checkpoint remains separate from the target QAT represented model.

GPU-only adaptation also needs explicit offload controls. The installed source copies saved activations toCPU when the `unsloth` offloaded checkpoint mode is used. Ordinary True checkpointing, offload_embedding=False and no layer offload are source-level alternatives, with their actual tensor placement/traffic still to verify. Planner no-placement tables can also remain onCPU. Preserve notebook defaults in the reference cohort and record any adaptation deltas.

All six exported files match exact installed sizes/hashes and parse without importing packages. No framework, model/tensor/native-library payload, GPU, environment change or authority operation occurred in this review. The companion JSON records line-specific evidence and minimum next actions.
