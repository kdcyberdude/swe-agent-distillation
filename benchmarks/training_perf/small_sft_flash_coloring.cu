// Fixed local512/D256 native Flash backward with ordered disjoint dQ writers.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <vector>
#include "flash.h"
#include "flash_bwd_preprocess_kernel.h"
#include "flash_bwd_kernel.h"

namespace small_sft_colored_kernels {
using Params = FLASH_NAMESPACE::Flash_bwd_params;
using Traits = Flash_bwd_kernel_traits<256, 64, 32, 8, 4, 1, 2,
                                      true, true, cutlass::bfloat16_t>;

__global__ void prepare(const Params params) {
    FLASH_NAMESPACE::compute_dot_do_o<true, Traits>(params);
}

__global__ void colored(__grid_constant__ const Params params, const int color) {
    const int block = 18*blockIdx.x + color;
    if (block < (params.seqlen_k + 31)/32) {
        FLASH_NAMESPACE::compute_dq_dk_dv_1colblock<Traits,
            false, false, true, false, false, true, false, false, false, true>(
                params, blockIdx.y, blockIdx.z, block);
    }
}

__global__ void finish(const Params params) {
    FLASH_NAMESPACE::convert_dQ<Traits>(params, 1);
}
}  // namespace small_sft_colored_kernels

std::vector<at::Tensor> small_sft_colored_backward(
        at::Tensor incoming, at::Tensor query, at::Tensor key, at::Tensor value,
        at::Tensor output, at::Tensor lse) {
    using namespace small_sft_colored_kernels;
    TORCH_CHECK(query.is_cuda() && query.scalar_type() == at::kBFloat16);
    TORCH_CHECK(query.dim() == 4 && query.size(0) == 1 && query.size(2) == 8
                && query.size(3) == 256 && query.size(1) > 0 && query.size(1) <= 32768);
    for (const auto& tensor : {incoming, key, value, output}) {
        TORCH_CHECK(tensor.device() == query.device() && tensor.scalar_type() == at::kBFloat16
                    && tensor.sizes() == query.sizes() && tensor.stride(-1) == 1);
    }
    TORCH_CHECK(query.stride(-1) == 1 && lse.device() == query.device()
                && lse.scalar_type() == at::kFloat && lse.is_contiguous()
                && lse.sizes() == at::IntArrayRef({1, 8, query.size(1)}));
    const c10::cuda::CUDAGuard guard(query.device());
    const int length = query.size(1), rounded = (length + 127)/128*128;
    auto dq = at::empty_like(query), dk = at::empty_like(key), dv = at::empty_like(value);
    auto accumulator = at::empty({1, rounded, 8, 256}, query.options().dtype(at::kFloat));
    auto delta = at::empty({1, 8, rounded}, query.options().dtype(at::kFloat));
    Params params{};
    params.q_ptr = query.data_ptr(); params.k_ptr = key.data_ptr(); params.v_ptr = value.data_ptr();
    params.o_ptr = output.data_ptr(); params.do_ptr = incoming.data_ptr();
    params.dq_ptr = dq.data_ptr(); params.dk_ptr = dk.data_ptr(); params.dv_ptr = dv.data_ptr();
    params.q_batch_stride = query.stride(0); params.q_row_stride = query.stride(1); params.q_head_stride = query.stride(2);
    params.k_batch_stride = key.stride(0); params.k_row_stride = key.stride(1); params.k_head_stride = key.stride(2);
    params.v_batch_stride = value.stride(0); params.v_row_stride = value.stride(1); params.v_head_stride = value.stride(2);
    params.o_batch_stride = output.stride(0); params.o_row_stride = output.stride(1); params.o_head_stride = output.stride(2);
    params.do_batch_stride = incoming.stride(0); params.do_row_stride = incoming.stride(1); params.do_head_stride = incoming.stride(2);
    params.dq_batch_stride = dq.stride(0); params.dq_row_stride = dq.stride(1); params.dq_head_stride = dq.stride(2);
    params.dk_batch_stride = dk.stride(0); params.dk_row_stride = dk.stride(1); params.dk_head_stride = dk.stride(2);
    params.dv_batch_stride = dv.stride(0); params.dv_row_stride = dv.stride(1); params.dv_head_stride = dv.stride(2);
    params.dq_accum_ptr = accumulator.data_ptr(); params.dsoftmax_sum = delta.data_ptr();
    params.softmax_lse_ptr = lse.data_ptr();
    params.b = 1; params.h = params.h_k = 8; params.h_h_k_ratio = 1;
    params.seqlen_q = params.seqlen_k = length;
    params.seqlen_q_rounded = params.seqlen_k_rounded = rounded;
    params.d = params.d_rounded = 256;
    params.scale_softmax = params.rp_dropout = params.scale_softmax_rp_dropout = 1.f;
    params.scale_softmax_log2 = M_LOG2E;
    params.p_dropout = 1.f; params.p_dropout_in_uint8_t = 255;
    params.window_size_left = 511; params.window_size_right = 0;
    params.is_bf16 = params.is_seqlens_k_cumulative = true;
    // All other fixed native fields remain zero: dropout/softcap/alibi/varlen,
    // deterministic split buffers, Philox use, and causal-only specialization.
    auto stream = at::cuda::getCurrentCUDAStream(query.get_device()).stream();
    const dim3 rows((length + 63)/64, 1, 8);
    constexpr int shared = Traits::kSmemSize1colblock;
    if (shared >= 48*1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(colored, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    }
    if (Traits::kSmemdQSize >= 48*1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(finish, cudaFuncAttributeMaxDynamicSharedMemorySize, Traits::kSmemdQSize));
    }
    prepare<<<rows, Traits::kNThreads, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    for (int color = 0; color < 18; ++color) {
        const dim3 blocks(((length + 31)/32 + 17 - color)/18, 1, 8);
        if (blocks.x == 0) continue;
        colored<<<blocks, Traits::kNThreads, shared, stream>>>(params, color);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    finish<<<rows, Traits::kNThreads, Traits::kSmemdQSize, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv};
}
