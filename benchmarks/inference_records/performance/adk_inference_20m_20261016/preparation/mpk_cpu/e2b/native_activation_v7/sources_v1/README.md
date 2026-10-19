# Native activation source proof, v7

Pinned official vLLM revision:
`ced6857afa0ea7b2e3f0846a62e1394e90f15607`.
The CUDA file moved to `csrc/libtorch_stable/activation_kernels.cu`.
Exact source URLs, SHA256 and byte counts are retained in official_sources.json.
Installed local activation.py and custom_op.py are byte-identical to these
pinned official Python sources (local_bindings.json). CUDA source provenance is
an exact official revision binding, not a claim that a local installed binary
was rebuilt or disassembled during this audit.

The intermediate BF16 boundary DOES exist in both original CUDA paths:

- Scalar: gelu_tanh_kernel<T> converts represented BF16x to float, computes
  x_cube=f*f*f; inner=BETA*(f+KAPPA*x_cube); evaluates tanhf(inner), then returns
  T(0.5f*f*(1+tanh)). compute calls ACT_FN(gate,alpha), receiving that scalarT
  before multiplication by float(up)+beta; the product is converted to scalarT.
- Packed: PackedTypeConverter<c10::BFloat16> is __nv_bfloat162. The activation
  converts each BF16lane to float2, computes the same GELU expression, and
  returns cast_to_packed. cuda_vec_utils.cuh implements this as
  __float22bfloat162_rn. packed_compute then converts this already-rounded
  BF16activation back to float2, multiplies by up+beta, and rounds with another
  cast_to_packed. gelu_tanh_and_mul chooses act_first=true, HAS_CLAMP=false,
  alpha=1,beta=0. B1 widths6144/12288 are divisible by the BF16 vector size, so
  source-level eligibility chooses the packed128-bit path; the256-bit path
  additionally requires num_tokens>128 and is ineligible for B1.

MODE6 has the same BF16 GELU→multiply operation boundary. Therefore this audit
adds NO FP32-fused mode and makes NO arithmetic replacement or automatic
selection. Plain upstream expressions may contract into FP32FMA under compiler
policy; MODE6 uses explicit __fmul_rn/__fadd_rn. Source alone does not prove
native bit parity. Likewise ::tanhf versus the admitted fast-math environment
must be tested on the selected native binary. Preserve the strict device gate.

Compiler evidence limits: official CMake passes VLLM_GPU_FLAGS derived from
Torch COMMON_NVCC_FLAGS, removes BF16-conversion disabling macros for CUDA>=12,
and adds configured thread/compression flags. The retained source-level build
helpers do not impose fmad=false or use_fast_math. No original selected native
wheel activation compile-command receipt was located in the closed selected
worker input report or native state receipts. Mirage kernel report commands
containing --use_fast_math belong to DIFFERENT selected standalone kernels;
they do not establish native vLLM activation flags. Installed local Torch common
flags are not substituted for the original wheel's build environment.

Actual runtime dispatch remains unverified until V5 GPU capture. CustomOp
initializes _forward_method via dispatch_forward: disabled→maybe-compiled
forward_native; enabledCUDA→forward_cuda. enabled() depends on actual cached
compilation custom_ops, explicit +/-gelu_and_mul, defaults and enforce flag.
Do not infer the selected method from source or eager mode alone.

Minimal correction instructions for the NEW copied V5 integration candidate
(original V5 sources_v1 remains immutable):

1. Require captured GELU dispatch to identify one of the audited original paths;
   staged FP64reference is correct for BOTH forward_native and forward_cuda.
   The earlier unverified else→fused reference assumption must be removed.
2. Keep the alternative fused FP64 expression only as a labeled diagnostic.
   Strict actual native BF16 output comparison and .01/.1 FP64 gates stay fixed.
3. Preserve the separately reviewed absolute trace stem correction under the
   numerical factory output directory. No original corpus/cap/seed/prompt change.
4. A gate failure must stop before full-model candidate. If it identifies an
   actual compiler-expression discrepancy, implement a NEW explicitly selected
   source-faithful callback after the measured failure; do not guess a variant.

Four stdlib-only source/dispatch/boundary checks passed. The BF16 fixture is
CPU algebra, not native CUDA numerical evidence. No Torch import, model load,
compiler, container or GPU work was performed during this wave.
