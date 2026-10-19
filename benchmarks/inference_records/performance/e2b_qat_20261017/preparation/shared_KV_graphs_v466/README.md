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

After the user-authorized historical artifact cleanup, GPU467 ran on Alex and
exited1 after226.26seconds without a timeout. Both graph variants were captured;
the candidate's graph identity replayed on all38 uniform q5 frames, additional
Torch reservation was30MiB, and native graph identities were restored. The
original exact output gate failed: native-before/native-after matched0/24
requests, native-before/candidate0/24, and candidate/native-after2/24. Shared
model/cache allocation therefore did not establish stable native controls and
does not attribute these differences to split2. Phase timings remain unqualified;
no candidate is promoted.

The separate CPU475 failure closure exits0 after2.05seconds, verifying all104
GPU source pins, all120 replies, graph selection, physical-page and canonical
position evidence while preserving the failed token gate. CPU468's success
closure was not dispatched. See the retained [failure audit](../../runs_shared_KV_graph_failure_CPU_v475/worker/results/audit.json).
This is diagnostic evidence, with no task-quality, useful-MFU or sustained
performance qualification. Best short ADK MFU stays36.45–36.51%.
