#ifndef MIRAGE_USE_CUTLASS_KERNEL
// Mirage use a flag (use_cutlass_kernel) to control whether use the cutlass
// version kernel or not.
#define MIRAGE_USE_CUTLASS_KERNEL 1
#endif // MIRAGE_USE_CUTLASS_KERNEL

#include "argmax.cuh"
#include "clamped_swiglu.cuh"
#include "embedding.cuh"
#include "identity.cuh"
#include "multitoken_paged_attention.cuh"
#include "reduction.cuh"
#include "rmsnorm.cuh"
#ifdef MPK_QWEN_ORIGINAL_GDN_MTP5
#include "qwen_control_guard.cuh"
#include "qwen_original_gdn.cuh"
#endif
#ifdef MPK_QWEN_ORIGINAL_FP8_N64
#include "qwen_original_fp8.cuh"
#endif
#ifdef MPK_GEMMA31B_ORIGINAL_QAT_TILE
#include "gemma31b_qat_tile.cuh"
#endif
#include "gemma4_primitives.cuh"
#include "gemma4_elementwise.cuh"
#include "rotary_embedding.cuh"
#include "silu_mul.cuh"

#ifdef USE_NVSHMEM
#include "allreduce.cuh"
#endif

#if MIRAGE_USE_CUTLASS_KERNEL
#include "linear_cutlass.cuh"
#include "moe_linear.cuh"
#else
#include "linear.cuh"
#endif // MIRAGE_USE_CUTLASS_KERNEL