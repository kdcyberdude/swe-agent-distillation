# Assigned-six GPU dense and parallel hash source assessment

CPU/source analysis only. No source changes, tensor payload reads or runtime actions.

## Measured preparation

The closed [assigned-six component](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/SHAREDFROZENASSIGNEDSIXPREP1/root_actual_component_closed_v1.json) passed every original410 dense and480 packed hash. Its coordinator preparation took **102.268s**; ROOT controller charge was **107.463s**. Dense branches took49.36–51.26s, packed branches19.21–21.06s. Dense copy timers account for2.46–2.89s and two CPU hashes8.48–8.88s per writer; remaining38.16–39.88s include file access, allocations, unpack/dequantization and other overhead. They are not isolated kernel timings.

After all writers joined, seal took0.262s and full890-range hashing took **34.889s**. Another10.126s elapsed before backing release. The scan covers75.109GB (2.153GB/s logical phase throughput); this is not DRAM bandwidth. Actual whole-host peak was75.703GiB.

## First change: parallelize the unchanged post-seal hashes

Use six parent-owned threads and the existing disjoint assignments. Every original SHA256 still hashes its entire original range after all four seals; compare the same complete890 expected digest map. Python permits native hash work across threads for inputs above2047bytes; every range here exceeds2.75MB. [Python3.12 hashlib documentation](https://docs.python.org/3.12/library/hashlib.html).

**Lifetime seam:** original [readonly_view](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/shared_frozen_memfd_backing_v1.py:86) mutates a weak-owner list. Create/register views serially in the parent, then let threads hash their disjoint views. Join all threads on every exit; release and drop all strong buffer owners, futures and exception frames before close or READY. Keep the parent’s exact FD/stat/owner/source proof. Never replace the final scan with pre-seal hashes or boolean receipts.

Shared backing bytes stay unchanged; only small view/digest state is added. Keep24CPU/160GiB peak/192GiB maximum. Sixfold scaling is unproved. Necessary controls are tiny exact serial/parallel hashes and failure/lifetime refusal, followed by one ROOT-owned full890 byte/cap/phase-clock component.

## Second change: original library decompression on each assigned GPU

The installed compressed-tensors0.17.0 [decompress](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/base.py:104) is device-generic: [unpack](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/helpers.py:132) allocates on the packed tensor’s device. Group dequantization casts signed int8 to scale dtype **before** multiplying by BF16 scale. [Exact helper](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/quantization/lifecycle/forward_helpers.py:244).

Smallest candidate: retain original CPU reader/stat/scheme/410 assignments; move only current int32 packed and BF16 scale tensors to the admitted GPU, keep weight_shape CPU, call the identical library function/cast, blocking-copy its BF16 result back, then use the original CPU memfd copy/two-hash guard. Keep the native packed branch/cache untouched and both branches’ failure joins.

This adds **16.474GB compressed H2D +58.573GB dense D2H**. CPU shared copy and117.147GB two-pass dense hashing remain. The largest projection output is231.211MB; named decompression buffers sum conservatively to1.568GB, **not an allocator cap**. Extra temporaries/context and concurrent repack need actual peaks.

Same operators do not establish CPU/CUDA byte identity: BF16 rounding, denormals, signed zero and NaN representation remain backend risks. No custom dequantizer or FP32 multiplication substitute is justified. Require one ROOT-owned all6 SM120/SM89 preparation with exact all890 final hashes, original layouts/lifetimes/UUIDs/cache/noStep,8GiB Torch/9GiB sampled-card/160GiB host caps and separate transfer/copy/hash clocks. Preserve failures; retain full training raw/state/fresh gates before promotion.

**Recommendation:** parallel post-seal SHA first, then one separate GPU-decompression component. No runtime gain or whole-cycle speedup is claimed. Exact source hashes, lines, clocks and formulas are in the [JSON](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_assigned_six_GPU_dense_and_parallel_hash_source_analysis_v1.json).
