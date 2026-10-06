# Next attention target: eight stable streams

**Proposed next step:** one default-off, fixed eight-stream successor to the working four-stream leaf and caller. Keep sixteen streams as a later target only if eight earns a material gain and passes capacity checks. This is a source plan; no implementation or runtime action has been performed.

## Opportunity and memory

Both saved original attention traces show four-CTA backward kernels. Eight simultaneous original calls could supply at most **32 CTAs**, versus sixteen with four streams: up to 18.8% of 5090 SMs or 25% of 4090 SMs if distributed across distinct SMs. Sixteen streams could supply 64 CTAs. These are conditional concurrency ceilings; actual overlap remains a measurement. Each query chunk already contains eight independent calls, so eight is the smallest next target that submits the whole chunk before its first drain.

For one queued call, let `m` be query rows, `l` its key interval, `h` its KV heads and `d` its head dimension. Explicit retained logical bytes are `16*h*l*d + 16*m*d`: FP32 K/V leaves and their gradients, plus BF16 output and dQ. Q is a view of the separately retained full input. Enumerating the unchanged traversal for every admitted length through 8,767 gives:

| Pending calls | Global logical queue MiB | Local logical queue MiB |
| ---: | ---: | ---: |
| 4 | 291.9375 | 79.96875 |
| **8** | **583.875** | **159.9375** |
| 16 | 1,159.875 | 319.875 |

These account for explicit tensor extents. Physical storage additionally depends on views/strides, GQA expand/reshape materialization, SDPA saved buffers/workspace, masks and allocator pools per stream. The measured four-stream global component peaks were 1,777,481,728 allocated / 2,883,584,000 reserved bytes. Adding only the eight-stream logical queue increment gives a planning illustration of 2,083,600,384 / 3,189,702,656 bytes; this is insufficient for capacity admission. ROOT reports the working CURRENT backward allocated peaks as 6.08–6.26 GB; the original field is `torch.cuda.max_memory_allocated`, measured after the backward reset. A full reserved peak is still required for the successor.

## Smallest source change

- Add a uniquely named eight-stream leaf and caller. Change only stream creation, round-robin modulo, pending limit, stream-count/fence statistics and their exact qualification predicates. Keep head4/query1024, tail/window traversal, `_attend`, forward, FP32/BF16 operations, CPU `copy_`/`add_` order and `_return_gradients` unchanged. Preserve the original four-stream source and proofs.
- Keep each packet's leaves/output/gradients/event strongly referenced through its drain. The current `pending.pop(0)` occurs before the event wait/copies; a drain exception can release that packet before the outer fence. The successor should **peek, execute the identical ordered drain, then pop after success**. Fence all eight streams even when one fence raises; failed fencing must refuse gradient inspection/Step.
- Reuse one caller-owned scope for the bounded backward branch. Every stream waits on the producer and records all four shared inputs. Drain completely before releasing unpacked inputs and returning original gradients; restore all 61 configs, fence and clear before the existing raw-gradient/Step gate. Avoid new contiguity conversions, caches, event reuse, pinned transfers or arithmetic changes.
- Retain the exact 8,767-token eligibility and original unsupported-call fallback before auxiliary tensor work. Whole long/unqualified workloads dispatch the original parent/worker before the new manifest, provider or stream scope. Eight stays disabled until its own closed component proofs exist.

## Focused acceptance gates

1. CPU fixtures: eight submissions before first wait; exact 72-call traversal and Q/K/V drain order; stable eight handles reused across calls; producer waits/records; event/copy failure retains packets until all fences; one failed fence still attempts the other seven; default-off/long fallback; generated final predicate accepts eight and refuses copied four-mode metadata. Reuse existing arithmetic review.
2. One global and one local 8,767 B/C/B against the working four-stream component: exact FW/dQ/dK/dV bytes, original kernel configuration, no tolerance, bounded ownership and unchanged 4 GiB reserved / 8 GiB host component caps. Capture shape/stride/storage-offset and pointer-deduplicated storage sizes in an untimed metadata pass; no tensor contents are needed for the storage inventory.
3. One untimed trace, outside speed timers, must show increased simultaneous original backward kernels and unchanged symbols/grids. Use its critical-path gain and measured allocated/reserved peaks to decide whether sixteen has value; a stream count alone cannot establish improved occupancy.
4. After those gates, reuse the closed CURRENT four-stream reference for one matched eight-stream update/export/fresh cycle: all-six exact unclipped gradients, native audit, unchanged AdamW/RNG/sole Step, export and fresh restore. Charge the complete cycle and publish the new source/profile identity. Preserve original long fallback and existing 32k qualification boundaries.

[Saved component evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_four_stable_streams_global_local8767_actual_component_readout_v2.json), [current full-cycle proof](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_FAST2_shared_host_MLP_stream_cycle_qualification_v1.json). Stream allocator lifetime and overlap rules: [PyTorch `record_stream`](https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.record_stream.html), [NVIDIA asynchronous execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html). Installed source remains authoritative for this environment.
