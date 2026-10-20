# Native FP32 output-head feasibility

The immutable image contains a native `head_dtype` override. The current
generation configuration leaves it unset, so the head follows BF16 model dtype.
Gemma4 projects through the tied head and then applies its 30.0 soft cap in the
resulting dtype. The checkpoint header confirms BF16 storage for the tied
262,144-by-1,536 embedding; the model configuration excludes `lm_head` from
quantization.

The existing CUDA FP32-head branch calls `torch.mm` with FP32 output on the
original operands, avoiding an FP32 copy of the entire head weight. This matches
the documented [PyTorch output-dtype API](https://docs.pytorch.org/docs/2.12/generated/torch.mm.html).
The installed image uses Torch2.13.0+cu130; runtime numerical/API behavior still
needs direct qualification on that build.

The CPU source probe passes four configuration cases and three dispatch cases.
It executes exact native methods with symbolic operands, checking default
argument/result forwarding, the CUDA output-dtype request without operand casts,
shape restoration and rejection of an incompatible quantized head. This is not
a tensor numerical test, memory measurement or runtime route witness.

This supplies a possible fidelity investigation without a custom output kernel.
It does not prove that the head causes observed logit variation, improves task
quality or speeds up inference. Native FP32 projection also changes the precision
of subsequent softcapping, so it is an arithmetic candidate requiring the original
qualification contract. Any admission needs actual BF16 model inputs, FP64
reference/error/outlier checks, bounded operation timing and memory checks,
actual target/draft scope verification, and full task-quality validation.

No output-head flag or current prepared/running job is changed. See the
[CPU route proof](CPU_route_proof.json), [probe source](../audit_fp32_head_source_v502_cache.py),
[native source capture](source_capture.json), and [configuration/version capture](config_source_capture.json).
