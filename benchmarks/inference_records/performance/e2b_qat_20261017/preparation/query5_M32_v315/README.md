# Five-query global attention operation

Both19-pin physical GPU0/2 jobs finish2026-10-18 at23:05:44UTC with exit0 after
26.29/25.34s. All actual launch UUIDs and sources verify at closure. The ten CPU
source-inversion/selection/drift tests and both actual-controller argv replays
pass before admission. The initial runtime without pytest is retained; the
existing host test environment passes without installing packages.

Native global GQA uses two query positions per block. This candidate selects
four positions/M32/four warps only when max_query==5/global512, retaining the
original kernel, FP32 arithmetic, native2D dispatch and every other host path.
This differs from the retained V123/V124 split-KV candidates. No serving policy
changes in this operation screen.

All nine cases pass the original represented-input FP64 budget on both cards,
with bit-identical native/candidate BF16 samples in eager and graph modes.
Inputs are the original controlled-retrieval31,485-token capture, not ADK actor
inputs. Cases cover native q1/2/3/4 guards,64/80/128 physically separate near32K
q5 contexts, ragged causal/page boundaries, unused-slot NaNs and finite negative
scores. Numerical checks precede ten alternating warm/evicted timing calls.

| q5 contexts |5090 native/candidate graph ratio |4090 native/candidate graph ratio |
| --- | --- | --- |
|64 |1.4447–1.4449 |1.1370–1.1396 |
|80 |1.4567–1.4694 |0.7658–0.7672 |
|128 |1.1147–1.1210 |1.0131–1.0139 |

The32-pin CPU V316 audit completes23:12:30UTC with exit0 after27.96s. It first
preserves both GPU outcomes, sources, workers and sampled BF16 bytes, then uses
the pinned image without GPU devices to recompute fresh CPU FP64 from the
original BF16 Q/K/V. Every output/error/bit diagnostic and timing median
rederives. Root-owned originals retain their bytes, owner, mode, inode and
mtime; FP64 references remain on Alex. V317 verifies32 source pins and38 copied
CPU queue/source/worker/report files.

The4090 regression at80 contexts rules out a blanket serving switch. The three
positive5090 shapes justify a separate guarded model-compatibility proposal;
intermediate shapes and full-workflow gains remain unmeasured. No model/task
accuracy, ADK throughput, MFU or sustained qualification follows from this
operation result.
