# BF16 represented-weight cache at speculative graph row sizes

This cache path is rejected. GPU409 exits0 after42.83seconds on physicalGPU0/
RTX5090; all30worker numerical/finite/graph cases pass. The independent
[V410 audit](closed_audit_v410.json) verifies all21source pins and rederives all
60warm/evicted timing ratios from the raw samples. No matrix at320/512/640rows
reaches the declared1.20× gain in both cache states, so the two-matrix shortlist
gate is empty. No4090or full-model successor is admitted.

| Rows | Observed result |
| --- | --- |
| 128 | Small down projection gains1.215×/1.242×; several other projections regress |
| 320 | Most ratios are close to or below1.0 |
| 512 | QKV gains are not1.20× in both states; small down projection ratios0.756/0.857 |
| 640 | QKV and down projections regress; gate/up gains are about1–2% |
| 8192 | QKV/gate/up gains are modest; down projections regress |

Ratios are native Marlin time divided by candidate time. Each state has ten
rotated measurements after graph capture and warmup. Eager V39 gains did not
justify assuming graph gains at the current speculative row sizes. This result
rejects this implementation; it does not establish a BF16 or hardware limit.

The operation preserves original captured BF16 operands, signedW4/group32
weights/scales and strict FP32 accumulation, with TF32 and reduced BF16/FP16
reduction disabled. The candidate explicitly rounds represented weights to BF16,
as in the earlier numerically qualified V39 cache. Original FP64 bounds and the
candidate/native RMS bound remain unchanged. Every full graph output matches
its own eager operation word-for-word. Intermediate heights reuse exactly the
original64M128 reference rows/all output columns; other rows are finite-checked.
This limitation is explicit and provides no full-model accuracy qualification.

The [CPU preflight](CPU_preflight_v406.json) checks all30cases against actual
immutable reference/header/row bytes without importing Torch or using a GPU.
A host permission error reading the original root-owned reference is preserved;
bounded read-only Docker access leaves original modes/owners/bytes unchanged.
GPU407 then fails before CUDA because its scratch guard queried an uncreated
work parent. Two focused CPU regressions pass after checking the existing
artifact filesystem instead. GPU409 changes only that guard and its namespaces.
The first failure and both complete queue/source snapshots remain retained.

The one-card bound is4CPU,22GiB Docker/24GiB queue RAM,12GiB GPU memory and
380s child/420s whole. Peak reserved device memory is2.48GiB. No actor, grader,
ADK workspaces, reference fixes or GPU6are involved. All original raw tensors
remain on Alex, including60,955,208bytes of sampled outputs whose independent
SHA256/header check verifies60BF16 tensors. Source/log/result metadata is copied
into the Git inference records. The numerical gates are worker-reported;
V410does not repeat FP64 arithmetic for this already rejected timing candidate.

There is no new ADK prefill/generation rate, same-window power/bandwidth, task
quality, actual32K occupancy or useful-MFU result. V402's host-setup screen
remains separate and awaits64GiB scratch admission or the pending explicit
idle-cache cleanup approval. Best audited short MFU remains36.45–36.51%;
600s/all-ten-minute >50% and unchanged task accuracy remain unqualified.
