# Native near32K sampling-state diagnosis

The split2 model pair456/457 fails its declared across-engine output gate:
3/72post-primer requests match, despite each engine's repeats matching.
Separate native449/456 controls also differ on21/24requests. This investigation
keeps the actual temperature0.2/top-p0.95/seed42 protocol and the original
QAT/BF16/MTP4 standard verifier. It diagnoses native variation without changing
the candidate, sampler, arithmetic, quality margin or actor policy.

CPU460 passes four observer lifecycle/forwarding/copy/bound/exception tests,
then imports the real installer chain in the pinned image without CUDA. The
readout adds five CPU alignment regressions: request/absolute-position/token
prefix keys survive changed batch/row ordering, while different unaccepted
draft tokens receive different conditioning keys. The source proof's explicit
seed42 behavior is reused; actual GPU state remains a separate question.

Two serial fresh native engines preserve the original24private31485-token
prompts, unique salts, source/checkpoint hashes, V2/uni/async/P8192,32768limit,
120-token graph ceiling, cold1token warm, saved128token primer and three original
128token post-primer passes. Only the observed pass installs instance hooks.
The first six sample calls include partial admission: the prior trace starts
with one request followed by mixed24request work, so full-batch-only snapshots
would miss an early divergence. GPU states, positions, tokens, mappings, raw
target logits before sampling mutation, any cached verifier draft logits and
sampled IDs/counts are cloned on stream. Native arguments and return objects
are forwarded unchanged. There are no per-step waits or added random draws.
Parent methods restore and perform their one final synchronization before
separate immutable frame files are saved on Alex.

Each engine is bounded at4CPUs/24GiB host/30GiB GPU/420seconds, maximum six
snapshots/1.5GiB payload, and20GiB Alex startup headroom. No serving port or
ADK workspace is created. PhysicalGPU6, unrelated owners and existing six-card
comparisons are excluded; completion/admission snapshots are retained.

NativeA461 and nativeB462 exit0 after224.01/220.91seconds. Both original
within-engine output gates pass with the observer active. Each captures six
frames, including initial1request and mixed24request calls. A461 payload is
266,907,988bytes. Target logits are BF16 with262144columns. Cached draft logits
are absent, consistent with the exact native configuration's greedy proposal
default; its point-mass proposal IDs remain present in the captured input
mapping. No probabilistic drafter is silently substituted.

The independent [CPU463 closure](../../runs_native_sampling_CPU_v463/worker/results/comparison.json)
exits0 after4.97seconds. It verifies both100pin source snapshots, all240
replies/ledgers/private pages and full snapshot hashes/bounds. Both engines'
active GPU seeds42, temperature0.2 and top-p0.95 match their CPU states; sampled
IDs match final client prefixes. Only1/24across-engine outputs matches.

All454raw target rows aligned by logical request, absolute position and
represented input prefix differ. The first divergence is already present at
the final prompt position31484, before any stochastic output. Its finite masks
match;226,667/262,144BF16 logits differ, with normalized RMS0.01482 and maximum
absolute difference0.3125. Explicit seed omission is not supported by this
capture. These differences precede sampling but do not locate an upstream
kernel or prove identical cached K/V bytes. Raw logits include all vocabulary
columns; numerical deltas are diagnostics, not an accuracy or quality verdict.

The subsequent [CPU470 reconstruction](../sampling_replay_v469/README.md)
reproduces20/20actual first-divergent draws across10captured cases under the
same prefix/position/seed/proposal, in2.05seconds. CPU FP32 and FP64-log winners
agree, and all winners exceed the entire5%top-p removal budget. This supports
sensitivity to native logits rather than missing seeds; CPU logarithms and
inferred inactive additional transforms are not a GPU processed-mask or
bitwise-sampler proof. No native sampler or quality gate changes.

The [CPU archive](../../runs_native_sampling_CPU_v463/retention_manifest.json)
retains118files/3,183,259bytes, including both canonical active ledgers, the
complete comparison, source snapshots, receipts and logs. Full tensor files
remain on Alex at the original GPU manifests' hashed paths. The prepared
[shared-model graph comparison](../shared_KV_graphs_v466/README.md) will compare
native/split2/native after capturing both variants before real prefix warmup.
Its original exact output gate remains unchanged.

A lightweight comparison of already retained native449/456 cold ledgers finds
the same93aggregate warmup-step sequence, including query counts, canonical
FLOPs, request counts and unused work. This weakens a simple aggregate-schedule
explanation, but proves neither per-request prefill arithmetic nor K/V identity.
The [comparison](cold_warmup_aggregate_comparison_v464.json) retains that limit.

All GPU receipts, CLI logs, sources, phases, request metadata and snapshot
indexes are retained in sibling run directories. Full logit tensors and raw
128MiB ledgers/caches remain immutable on Alex with hashes and exact paths.
All capture timings are unqualified. No prefill/output speed, power/bandwidth,
task quality or useful-MFU result is promoted. Best short ADK MFU remains
36.45–36.51%; sustained>50% and zero-loss quality stay open. The existing full
ADK scratch-placement exception remains pending; no guard is reduced or
additional artifact deletion performed.
