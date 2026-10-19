# Native graph descriptors for the current MTP4 recipe

The bounded CPU audit exits successfully in 0.064 seconds with a 256 MiB address-space
limit, one idle-priority logical CPU and no Torch/GPU execution. It executes the exact
installed native enum, rounding, descriptor, candidate-generation, compatibility,
LoRA-resolution and dispatch method bodies. Constructor fields are supplied
explicitly; captured-descriptor availability is simulated. The existing native
model-runner/default review establishes uniform rather than variable-length
decode for standard MTP4. Actual control startup reports FULL_AND_PIECEWISE and
51 full descriptors, matching the CPU result.

| Capture list | FULL descriptors | PIECEWISE descriptors |
| --- | ---: | ---: |
| Control, maximum 512 |51|57|
| Same list plus 640 |53|58|

The additions are full 515/103 requests, full 640/128 requests and piecewise 640.
Native rounding previously excluded 515 because it exceeded maximum 512. In all
128 simulated uniform-length-5 request counts, dispatch is unchanged through 100;
101–103 can select full 515, and 104–128 can select full 640. The latter descriptor's
128 context count satisfies one existing guarded q5 predicate on 5090. No other
kernel eligibility condition or actual call selection is inferred. Negative
LoRA, oversized-batch, microbatch and nonuniform cases retain native fallback.

This changes interpretation of the pending screen: one extra capture-list entry
can add three target descriptors and can change existing guarded kernel shape
eligibility through padding. A gain would not isolate replay from padding or
kernel-shape effects. The old slower 640 experiment and all original memory,
preemption, context, error, work and quality guards remain. No capture/replay,
memory allocation, speed, quality, useful-work or MFU claim follows from CPU
dispatch simulation; padding earns no useful FLOPs.

See [CPU result](descriptor_readout.json), [source conditions](source_conditions.json),
[bounded execution](CPU_receipt.json), and the
[audit source](../audit_graph_descriptors_v502_cache.py). Native source was read
from immutable image bfbd20c in GPU-free read-only 128 MiB containers. GPU and CPU
closure manifests were not changed by this additional analysis.
