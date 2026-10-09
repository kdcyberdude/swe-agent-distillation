# Current native group selection

Select layer4 gate/up as the cheapest bounded preparation/residency screen. It ties with the other59 gate/up groups for the largest layout and highest per-group staging-request volume, and has retained original GPU1 forward/prepared-byte witnesses. This is a held descriptor, not a dispatched experiment.

| Group N × K | Layers | Resident q/scales bytes/group | Preparation calls/group | Layout accesses/group | Represented repeated input bytes/rank/update |
|---|---:|---:|---:|---:|---:|
| 43008 × 5376 | 60 | 130,056,192 | [12] | [3] | 23,410,114,560 |
| 16384 × 5376 | 50 | 49,545,216 | [14] | [6] | 14,863,564,800 |
| 5376 × 21504 | 60 | 65,028,096 | [6] | [3] | 11,705,057,280 |
| 20480 × 5376 | 10 | 61,931,520 | [8] | [5] | 3,096,576,000 |
| 5376 × 8192 | 50 | 24,772,608 | [2] | [2] | 2,477,260,800 |
| 5376 × 16384 | 10 | 49,545,216 | [2] | [2] | 990,904,320 |

All six ranks have240 unique groups,1,980 native forward/preparation calls and830 CPU-layout accesses. Unique I32/BF16-scale layout bytes are16,535,715,840 per rank. Source-implied repeated layout input requests total56,543,477,760 bytes per rank/update. These are represented byte volumes derived from calls and the original preparation path; they are not measured wire traffic, bandwidth or critical cost.

The selected group is `text_model.layers.4.mlp.gate_proj` plus `up_proj`, ordered checkpoint stems `model.language_model.layers.4.mlp.gate_proj`, `...up_proj`, N43008,K5376. I32 q layout is[672,43008],115,605,504 bytes; BF16 scales[168,43008],14,450,688 bytes; total130,056,192 bytes. Each rank records12 forward/preparation calls and3 layout/preparation requests, implying9 original GPU-cache reuse calls and390,168,576 represented request bytes. Gate slice[0,21504], up slice[21504,43008]. Per-rank actual input shapes, strides, source phases and sample ordinals are in the JSON.

Use the old retained `v.X` fixture[1,2047,5376] BF16 first1024-row chunk and exact original contiguous route for a representative operation. Its declared SHA and current file stat are retained; no654MB payload or fresh hash was read. Existing layer4 gate/up native Y and packed/scales hashes are available. This is not currentupdate6 tensor data, which the scalar profile did not capture.

The complete input-VJP column remains held: the old aggregate asserts native VJP equivalence but lacks an exact selected layer4 gate/up incoming-gradient/dense-W tensor key/hash/reference join. Original backward requires effective dense BF16 W[21504,5376] and incoming[1,1024,21504], with BF16 reduced-precision reduction disabled. Name and pin the existing same-input reference or admit a bounded fixture extraction before claiming complete forward+VJP correctness; do not substitute attention v.W or invent gradients. Packed residency does not remove dense backward/FSDP.

Proposed operation envelope: one root-leased GPU1 UUID `GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67`, CPU1/math1, RAM4GiB, board2GiB, allocator1.75GiB, worker60s/queue90s/active20s and at most4 matched ABBA intervals. Persistent packed group and any single pinned staging group are each capped130,056,192 bytes, below the original306,561,024-byte per-layer packed cap. This is a single-group bound; whole-residency feasibility belongs to `local_attention_structural_route`. If original dense-W/VJP buffers do not fit, keep the screen held. No GPU availability or dispatch is inferred.

First compare original q/scales/Y bytes, immutable versions and cleanup. Then, after the VJP fixture dependency closes, compare the complete unchanged dense-W VJP and allocation-inclusive short timings. Candidate residency preserves the same requests and exact prepared bytes; bounded staging is a separate option requiring explicit overlap evidence. No new best, training quality or hardware-limit claim.

Evidence: [sft31-current-cached6-layout-reuse-readout-resume-20261009-result-v2.json](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-cached6-layout-reuse-readout-resume-20261009-result-v2.json), [operation.json](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_packed_gpu_retention_operation_resume_20261008_gpu1_v2/worker/operation.json).
