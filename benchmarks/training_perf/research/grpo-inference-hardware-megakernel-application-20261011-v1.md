# Hardware-specific GRPO inference work

Recorded: 11 October 2026, 01:52 IST. Both GRPO inference tracks are active;
large SFT continues and small SFT stays parked. This is an execution design,
not a performance or hardware-limit claim.

## First-principles decision

Separate prefill, decode, sampling, inter-device communication, task execution,
reward verification and learner work. Current retained evidence does not establish
that inference exceeds70% of either current complete cycle. With an inference
fraction p and inference acceleration s, unchanged-other-work complete-cycle
speedup is1/((1-p)+p/s). If p=0.7, a3x inference gain gives1.875x whole-cycle
speedup and the infinite-inference bound is3.333x. These are conditional arithmetic,
not measured current gains. Genuine updates and complete cycles remain required.

For a fixed represented operator, latency is bounded below by each necessary
resource demand: useful FLOPs / sustainable same-shape compute, necessary bytes /
sustainable same-pattern memory service, necessary communication / loaded fabric
service, and dependency depth. A useful estimate must identify cache hits, packed
weight/scales, LoRA reads, KV lengths and any rereads. Adding overlapping time
brackets double-counts costs. Dividing nominal bytes by latency gives an effective
rate, not a physical DRAM counter measurement. Neither GPU busy time nor a flat
performance line proves a ceiling.

Prefill exposes matrix products across prompt positions. Low-batch decoding has
less reuse per weight read and sequential token dependencies; optimize its memory
service and launches as well as compute. Preserve K6 independent original task
attempts and the sampler distribution. Batching within the original group may be
useful only with unchanged behavior-probability records and RNG semantics. Do not
change model, reward, context, tokenization or generation policy to inflate speed.
[NVIDIA inference mechanisms](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization).

## Current candidates

Small model: an exploratory retained5090/B1 actor profile attributes22.738ms of
108.651ms GPU kernel union to LoRA expand. Installed-vLLM sources are the authority;
the local checkout differs. First screen a B1/rank32 launch specialization of the
existing kernel. Reuse its dot/cast/add contract and compare actual outputs and
matched warm timings. Graph replay and prefix caching are already enabled. A fused
shrink/expand or GEMV/LoRA kernel is a later option if launch/scratch costs remain
exposed; reductions must finish before consumers and rank32 intermediates must
remain valid until every consumer completes. The original64MiB capture failed;
this diagnostic is not a qualified whole-actor or whole-cycle baseline.

Large model: the retained warm versus evicted Marlin operation shows that weight
preparation dominates the evicted component. Current full actor residency may
already remove that cost. Establish applicability before counting it as a target.
Audit actual current prefill/decode, LoRA, KV and launch geometry. If the retained
phase evidence cannot identify a dominant current cost, use the prepared bounded
native ACTING-request profiler rather than invent a whole-model kernel benefit.
Historical training MLP input-VJP megakernels are separate operators and were
slower with compilation; they do not establish an inference improvement.

## GPU data path and scheduling

The retained topology is three5090s and three4090s on PCIe4x16, no NVLink, with
all30 directed P2P edges. GPU6 remains excluded. The patched driver exposes direct
GPU peer access, so communicated tensors can stay on GPUs. A PCIe path crossing a
host bridge does not imply a CPU-memory payload copy. Host orchestration and
initial disk loading are different from CPU-staged GPU-to-GPU communication.

The device capability inventory advertises no native peer atomics. Use explicit
peer copies and event dependencies rather than assuming one remote atomic task
queue. Retain separate input-ready and storage-retired events, pinned buffers and
bounded queues. Persistent blocks must leave producer progress possible; fusion
can reduce launches yet reduce occupancy or effective memory bandwidth. SM89 and
SM120 need separate launch/occupancy choices with the same model contract.
[CUDA multi-GPU semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html).

CUDA graphs already amortize repeated submission. Cross-stream capture must join
back to the origin stream, and replay must obey address/lifetime rules. Avoid
adding a second persistent scheduler before proving that existing graphs leave an
exposed launch cost. Serving/NVLink fused-collective results are mechanisms to
study, not our PCIe measurements.
[CUDA graph semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html).

## Bounded execution and qualification

CPU43 owns small inference preparation, CPU45 large inference preparation, CPU44
the large-SFT reader, CPU46 actual readouts and CPU47 metadata. Root admits GPU
jobs after owner/lease checks. A one-card operation screen does not measure
complete-cycle speed or sustained training MFU. All-six performance comparisons
reserve GPUs0-5 exclusively and exclude heavy shared-host profiling.

Declare the decision, source/version/input/shape pins, memory/time limits and
numerical policy before launch. Reuse cheap semantic and finite references;
stop clearly slower candidates. Keep numerical, pilot and broader quality separate.
Promote inference performance only at its measured scope. Ultimately close genuine
learner updates and matched complete-cycle wall/energy and equivalent-quality cost.
Small TRAIN29 all-zero rewards preserve the original skip. Large current TRAIN7
attempt2 timed out; failures remain charged and visible. Neither current recipe
has a qualified complete-cycle result yet. Keep the dashboard local and quiet.
