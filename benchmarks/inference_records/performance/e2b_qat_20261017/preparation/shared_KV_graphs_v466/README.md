# Shared-model native/split2/native graph diagnostic

The static24-context split2 candidate passes the unchanged operation FP64
gates but fails cross-engine model output parity. Separate native engines also
differ; the [sampling audit](../native_sampling_v460/README.md) finds actual
GPU sampling parameters agree and target logits differ before the first draw.
The [CPU470 reconstruction](../sampling_replay_v469/README.md) also reproduces
all20captured first-divergent tokens from10cases using the same prefix,
position, seed and proposal. This reinforces the shared-model comparison;
it does not alter its exact output gate or confer quality qualification.

This diagnostic captures both native and candidate q5 graph variants on one
loaded model before real prefix warmup. It switches only FULL120-token,
24-request/q5 descriptors, leaving unrelated graph identities intact. The
throwaway native graph-memory profiler stays unchanged. The candidate uses the
same retained split2 arithmetic and small-batch selector; it introduces no
precision, sampling or model change. Native generation controls bracket the
candidate using one loaded model and warmed prefix cache. This does not
independently prove every K/V byte is equal across phases.

Ten CPU regressions pass for graph selection, object/descriptor restoration,
profiling exclusion and exception handling. Seven additional readout regressions
reject missing replay evidence, changed output/cache counts, unrestored native
graphs, an active candidate or excess additional memory. The complete installer chain also
imports in the pinned image without initializing CUDA. Both variants must be
prepared, candidate Python capture calls must be present, actual candidate graph
identity must replay on every uniform q5 frame, and the original native graphs
must restore. The original exact output gate remains: all three128-token seeded
temperature0.2/top-p0.95 arrays, stops, input and cache counts must agree. A
separate CPU audit will verify all120replies, source pins, full/fused graph modes,
canonical positions and disjoint nearfull physical pages.

The [prospective contract](prospective_contract_v466.json) bounds one engine at
4CPUs/24GiB host/30GiB GPU/420seconds, with20GiB Alex startup headroom and
512MiB maximum additional Torch reservation for alternate graphs. The latter is
not a total CUDA graph memory estimate. The0.8native memory utilization stays.
No network, serving ports or ADK workspaces are created. PhysicalGPU6 and all
unrelated leases remain excluded.

GPU467 and its independent CPU468 closure are prepared with104source pins,
but unqueued: Alex has19.92GiB free at15:09UTC, below the
unchanged20GiB guard. No artifact is deleted and no runtime is moved to the
system disk. The existing full-ADK placement exception remains pending. Even a
clean diagnostic would only admit a wider serving/quality proposal: sustained
>50% useful MFU, common-window counters/energy and zero-loss task quality remain
unproven. Best short ADK MFU stays36.45–36.51%.
