# Executable original-weight operation preparation

The new `original-weight-worker-v1.py` and `original-weight-controller-v1.py`
are default-off executable sources. They do not import frameworks, touch the
checkpoint binary, issue authority, or initialize CUDA on their default paths.
The runtime preparation JSON records 17 exact source hashes and the current
config hash. All delivered sources should remain immutable during review/run.

Root must first provide an actual header witness. Its required schema/fields
are in the JSON: original model path, five-field closed-file identity, raw
header size/hash, exact selected header descriptors and original native QKV
ordering. The worker opens that exact file once, verifies the open identity,
reads the header once, and reads each selected packed/scale tensor once.
It checks the closed identity afterward and retains selected payload hashes.
It never hashes or mmaps the complete model. Header limit is 8 MiB; selected
payload limit is 50 MiB, including Q's original I64 shape tensor. With distinct
V the expected selected bytes are 49,545,232; K reused as V is 37,158,928.
These are source-derived expectations, not an actual header witness. Any
different dtype, geometry, extra quantization state or cap excess stops admission.

The worker checks the original nibble inverse against compressed-tensors'
independent `unpack_from_int32`, then verifies complete BF16 represented-weight
identity against `PackedQuantizationCompressor.decompress`. The tested helper
is the prior tiled `original-weight-operation-prep-v1.py`. Original Q is
[8192,5376], with group-32 BF16 scales. Native repacking follows the current
installed signature exactly: `gptq_marlin_repack(q.t().contiguous(), size_k,
size_n, num_bits=4, is_a_8bit=False)`; it does not invent a synthetic layout.
Native forward uses full fused [16384,5376] QKV and the contiguous Q slice
[0,8192], matching the current selector, including missing-V fallback.

M=1,2,6,64 use controlled BF16 X/G and unchanged predeclared FP32-reference
stability/error gates. The existing resident operation owns the reconstructed
GPU weight through backward; saved-tensor hooks are set to fail if invoked.
There is no CPU saved-weight offload, forward surrogate, FP64 path, LoRA update,
actor-operand claim or full-policy qualification. Context is TRAIN #6
`rich_3882`, distinct from small-GRPO #5.

The controller preserves the prior explicit root delegation, exact GPU0 UUID,
queue-output ancestry, source/library/interpreter/review/lease binding, fresh
parent-bound worker permit and owned process-group cleanup. New schemas and
the `worker/original-weight-vjp` output path prevent reuse of the old synthetic
permit. Independent review must additionally bind the actual header-witness
hash and config hash. The fixed envelope is queue 180s, controller 170s,
worker 150s, CPU one thread, RAM 4 GiB and device 4 GiB (2 GiB additional
allocation plus 2 GiB reserve). Root creates the actual AP after review.

Cheap checks passed: source AST parsing, all three default-off entrypoints,
and six malformed in-memory witness rejections (header cap, dtype, orientation,
false root flag, byte count and overlapping ranges). These checks imported no
framework and read no checkpoint data. Numerical execution is pending the
actual root header witness and independent review; no AP or queue job was made.
