# Original-weight resident VJP operation preparation

Status: source-only preparation, no checkpoint binary reads, framework imports,
CUDA initialization, queue changes, or full-policy qualification. Current task
is TRAIN #6 `rich_3882`; small-GRPO task #5 is separate.

The first operation is `text_model.layers.0.self_attn.q_proj.base_layer.weight`,
mapped by `resum_training.checkpoint_key` to
`model.language_model.layers.0.self_attn.q_proj.weight`. The current native
selector removes `.base_layer` and uses that stem's original `.weight_packed`
and `.weight_scale`. The config establishes layer 0 as sliding attention:
Q is 8192 × 5376, with INT32 packed [8192,672] and BF16 scales [8192,168].
Expected fused Q/K/V geometry is [16384,5376], with Q output slice [0,8192].
These dimensions are config/source-derived; the original safetensors header
has deliberately not been opened. Root must confirm all descriptors, including
the selector's missing-V fallback to K, before payload admission.

The accompanying source reconstructs only Q's original represented BF16 matrix
(88,080,384 bytes), in bounded row tiles. Its operation is signed nibble unpack
minus 8 followed by BF16 group-32 scale multiplication, matching the current
compressed-tensors decompressor's cast/multiply order. It inverts the original
checkpoint packing, not Marlin's permuted storage. Compare its complete result
to the pinned CT decompressor before using it as the resident frozen weight.

Keep the current native fused QKV forward unchanged: concatenate the original
packed/scales in selector order, transpose, native repack/scale permutation,
uint4b8, no padding, atomic-add false, FP32 reduction, BF16 input/output, then
slice Q. The existing resident operation owns Q's BF16 weight through backward
outside saved-tensor CPU hooks; its input VJP is BF16 `G @ W`, with BF16 reduced
precision reduction disabled. The baseline selector saves this weight through
`save_for_backward`, which can enter the learner's CPU saved-tensor hooks.
This change addresses that one projection's saved-weight lifetime and removes
the need for a forward surrogate; it does not yet solve policy-wide residency.

The next useful bounded GPU test needs a new source-pinned original-weight
worker/controller and a fresh root permit. The existing worker is explicitly
synthetic-only and must not be reused to authorize checkpoint reads. Reserve
one eligible leased GPU, excluding GPU6, one CPU thread, 4 GiB CPU RAM,
2 GiB additional GPU memory plus 2 GiB reserve, and 180 seconds. Selective
packed/scales payload reads are at most 50 MiB, with an 8 MiB header cap;
expected fused payload is 49,545,216 bytes. Pin checkpoint identity, descriptors,
selected offsets and payload hashes, and recheck source/library authority.

Use M=1,2,6,64 with controlled BF16 X/G and actual checkpoint weight, preserving
the admitted synthetic worker's predeclared FP32-reference-spread, forward and
VJP error gates. Verify the represented-weight inverse, finiteness, immutable
weights, zero frozen-weight gradient, same-stream/version lifetime, absence of
CPU saved-weight transfers, memory caps and owned-process cleanup. Do not label
controlled X/G as original actor operands. Bind TRAIN #6 fixture metadata for a
later retained actor X/G check; no inference rerun is needed just to obtain
another number. This operation cannot qualify full GRPO cycle performance,
training quality, attention/adapter gradients or whole-learner VRAM fit.

The JSON records exact current source hashes and the cost/prerequisite contract.
Validation here was stdlib-only AST parsing and config/dimension arithmetic;
373,379 pinned source/config bytes. The helper remains default-off and has not
been executed with tensors.
