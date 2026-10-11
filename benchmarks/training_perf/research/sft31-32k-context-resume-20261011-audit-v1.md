# Current large SFT route at actual32768 tokens

The current placement + reverse-prefetch + local graph route is not a32K training route. Its selected examples contain1225–1952 tokens; the GPU5 first-local operation used1627. Model configuration supports262144 positions, but that does not make the current training implementation or fixtures32K-ready. Keep original31B W4A16 checkpoint, LoRA objective, BF16 represented activations, global causal attention, local1024 window, positions and supervised-token weighting.

## Concrete blockers in the current route

1. `sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py:108` rejects any31B trajectory example longer than2048. Actual frozen six-batch input/target hashes and hardware placement witnesses describe the old short examples. A new real32768 combined input/target fixture and assignment are needed; raising the guard, padding a short example, or repeating its tokens is not real long-context training evidence.
2. `sft31-current-attention-centered-BF16-training-resume-20261010-candidate-v1.py:25` admits only1225–1952. Its global query chunk1024 creates a1GiB FP32 plane per KV group at32K. Multiple logits/P/dP/packing temporaries coexist. `sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py` independently restricts total length and query starts to0/1024. Its actual pointwise Triton kernel is generic; the Python shape guards are the blocker.
3. Graph training V2/V3/V4 restricts lengths to the old per-rank inventory and first selected batch. Its two graph keys, retained2/3GiB cap and known layouts were not tested at32K. Capturing entire128-global-tile/32-local-tile operators also retains a different private pool. Start with graphs disabled; old graph gains do not establish32K fit or speed.
4. `BaseOutputCache.begin_cycle/chunk/begin_backward` requires tokens<=1952, ordinal0/1 and one/two chunks. The selected gate/up cache includes all60 layers and stores gate + up outputs plus exact original X. At32K that is177.1875GiB per rank, versus its10.555GiB cap. It must be disabled initially; merely replacing ordinal guards is invalid.
5. Every decoder retains an outer checkpoint input on GPU. The60 BF16 boundary tensors at32768×5376 have19.6875GiB logical storage before base shards, optimizer, current-layer work or attention. This alone leaves no viable22GiB route. Current inner-MLP checkpoint bypass further permits all32 MLP chunks' autograd intermediates to remain live during the outer replay. Chunking the forward GEMMs alone does not bound backward retention.
6. Current reverse-prefetch protocol, native count reader, cache retirement and graph boundary schedule assume one forward sweep then individual layer replay/backward59..0. Grouped checkpoint replay introduces additional forward layer visits inside backward. Reusing the old237-gather/480-join/1400-private-VJP and packing counts would reject correct new execution or miss an incorrect one. Raw slot lifetime and FSDP readiness must follow the actual grouped schedule; current layer owner cannot silently survive a replay of four layers.
7. Current strict corpus/placement/cache marker guards and six-batch counters are a real route dependency. Replace them with new long-example metadata while retaining example identity and global supervised-token normalization. No new model architecture, RoPE scaling, attention window, target selection, softcap or token weighting is required.

The native raw quantized weight shard and prepared-weight capacities are independent of T; do not multiply them by the context expansion ratio. Q/V and RoPE already have1024-token chunks, and the selected-logprob loss already checkpoints128 supervised tokens per vocab projection. These are reusable components, subject to the new outer schedule. Model configuration has H5376/I21504,60 layers,50 local and10 global,32 query heads; local16KV×D256/GQA2, global4KV×D512/GQA8. The model's K=V configuration does not justify counting every runtime K/V buffer as aliased; estimates below conservatively count the represented operands separately.

## First-principles memory

`memory-v1.json` records exact byte formulas. Sizes below are GiB, per rank, B1/T32768, and are components rather than an additive claim of measured peak:

| Component | GiB |
|---|---:|
| One BF16 residual/checkpoint boundary T×5376 |0.328125|
|60 original decoder boundaries |19.6875|
|15 four-layer group boundaries |4.921875|
|Four inner replay boundaries within one group |1.3125|
|One full gate or up BF16 activation T×21504 |1.3125|
|All60 gate/up/X cache |177.1875|
|One1024-token BF16 intermediate-width MLP plane |0.041016|
|Global Q/K/V BF16 |1.25|
|Global incoming gradient BF16 |1.0|
|Global dQ/dK/dV FP32 accumulators |2.5|
|Local Q/K/V BF16 |1.0|
|Local incoming gradient BF16 |0.5|
|Local dQ/dK/dV FP32 accumulators |2.0|
|Global group plane, old C1024 FP32 |1.0|
|Global group plane, candidate C256 FP32 |0.25|
|Local group plane, C1024 and at most2047 keys FP32 |0.015617|
|Dense all-head global attention score matrix FP32 |128.0|
|Full T×vocab BF16 logits |16.0|
|Existing selected128×vocab FP32 logits |0.125|

Returned BF16 gradients add another1.25GiB global/1GiB local while FP32 accumulators still exist. Probability and dP, dual BF16 high/residual packs, FP32 GEMM results, masks, allocator fragmentation, current weights and communication are additional. Whole-card caps remain30GiB ranks0/1/5 and22GiB ranks2/3/4. No sum here proves full training fit. A global query tile256 quarters the largest score plane while keeping all causal keys; local1024 already bounds its key range.

## Prepared next GPU operation

`attention-candidate-v1.py` is a minimal default-off extension of the current fused-pack provider: exactT32768, global query chunk256, unchanged local1024, unchanged masks, scale1, BF16 dual products/FP32 accumulators and exact query0 zero rule. It changes global chunk accumulation order, so it is provisional arithmetic and requires numerical qualification. It imports no framework until an explicitly supplied torch runtime calls `create(enabled=True)`.

`attention-fit-v1.py` performs one actual full32768 global forward and one VJP on represented synthetic BF16 operands with token-major production layouts. It allocates no dense all-head score matrix, exports no tensors, does not capture graphs, and reports finite status, full counts, timings and allocated/reserved peaks. Its purpose is shape/workspace fit and bounded runtime, not original-weight or training quality qualification. Start global because its key span and peak plane are the principal attention risk; run local next if global finishes. A256 global tile gives128 query blocks, and local has32 blocks. CPU shape/mask proof passed in `sourceproof-v1.json`.

`fit-PREP-v1.json` gives the exact root-selectable command: one leased GPU other than physical6; prefer5090 first;12GiB allocator ceiling,4GiB host envelope, one CPU thread,180s internal and185s external timeout with5s kill grace. Root retains whole-device monitoring. No GPU/queue/AP/lease action occurred in this preparation. Stop after one FW/VJP, OOM, nonfinite output or timeout; do not schedule another short N1 as a32K substitute.

If this fits, numerically compare selected global/local forward and dQ rows against FP64 references using identical represented BF16 Q/K/V/gO and an independently declared tolerance before training. Include late queries with the full32K key span, the1024-window edges, and dK/dV contribution accumulation; a finite-only result is insufficient. Compare reference error distributions, not exact hashes alone.

## Concrete GPU-resident full-training route

Disable all-layer gate/up cache and graph capture first. Keep current W4 owner, GPU-resident VJP, local/global fused-pack attention and selected-token128 loss. Restore per1024-token MLP checkpointing or a sequential custom MLP VJP that recomputes gate/up and accumulates weight/LoRA gradients before releasing each chunk. The original nested checkpoint implementation is available; its interaction with the current owner and replay counts must be exercised, not assumed.

Use four-layer outer checkpoint groups with inner layer checkpoints during replay. Existing `benchmarks/patches/resum_group_checkpoint_candidate.py` preserves original absolute position IDs, per-kind RoPE, full/local masks and model norm, and supports group4; it is a construction starting point, not a drop-in for current reverse raw prefetch. This reduces persistent boundary storage to4.922GiB plus a bounded group's inner boundaries, at the cost of extra recomputation and raw weight visits. First implement an explicit group forward/recompute/backward visitation schedule and owner lifetimes. A serial drained raw route may serve as the first correctness/fit control; then adapt reverse prefetch to the proven schedule. Do not carry the old raw ledger expectations into this workload.

The first full-model32K fit check should use one actual32768 example per rank, unchanged absolute positions0..32767 and original supervised positions, forward + loss + backward + one genuine Adam update, with all60 layers and all original220 trainable tensors. Maintain SFT loss `-sum(selected_logprobs) * world / global_target_tokens`; keep128-token checkpointed vocab projections and softcap30. A four-layer-only or attention-only pass is not sufficient to claim full training fit. If the GPU-resident group4 estimate still fails22GiB, increase recomputation/checkpoint grouping or implement sequence/context parallelism explicitly; avoid silently introducing CPU activation offload.

Prior `qat_bf16_context32k_backward_v18.py` inherits V12's explicit `old.activation_storage_context('cpu')`, synthetic16384prompt+16384action loss, and no optimizer update. Its factory22/native-forward component evidence is useful, but its32K capacity result cannot establish the present GPU-resident, placement/reverse/cache/graph route. The referenced old experiment directory was not present at the checked local path; no runtime success was inferred from source alone.
