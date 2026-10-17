r"""
Compile-time auto-tuning block: 

import torch
from math import inf, nan
from torch._dynamo.testing import rand_strided
from torch._dynamo.utils import preserve_rng_state
from torch._inductor.select_algorithm import AlgorithmSelectorCache
from torch._inductor.async_compile import AsyncCompile

async_compile = AsyncCompile()
generate_example_value = AlgorithmSelectorCache.generate_example_value
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
get_raw_stream = torch._C._cuda_getCurrentRawStream


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/b22fd1c8e7ce4fe9f4c0e37426b8bbabdbe68c2008131f5a3778813a84dc8880/inductor_cache/7a/c7azrcxhvndfnfejqjvnqcf6onn2d4r5sewvoldromhcbydz4ik6.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_red_fused_0 = async_compile.triton('triton_red_fused_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i32', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'out_ptr1': '*bf16', 'out_ptr3': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=5, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 2, 'min_blocks': None, 'autotune_grouping': True, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': False, 'xnumel_1': None}, 'kernel_name': 'triton_red_fused_0', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr3, xnumel_0, xnumel_1, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 5120
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_0
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x0 = xindex
        tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
        _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_1 = r0_index
            tmp1 = tmp0.to(tl.int64)
            tl.device_assert(((0 <= tmp1) & (tmp1 < 248320)) | ~(xmask), "index out of bounds: 0 <= tmp1 < 248320")
            tmp3 = tl.load(in_ptr1 + (r0_1 + 5120*tmp1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp4 = tmp3.to(tl.float32)
            tmp5 = tmp4 * tmp4
            tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
            tmp8 = _tmp7 + tmp6
            _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
        tmp7 = tl.sum(_tmp7, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_1 = r0_index
            tmp19 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp9 = tmp0.to(tl.int64)
            tl.device_assert(((0 <= tmp9) & (tmp9 < 248320)) | ~(xmask), "index out of bounds: 0 <= tmp9 < 248320")
            tmp11 = tl.load(in_ptr1 + (r0_1 + 5120*tmp9), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp12 = tmp11.to(tl.float32)
            tmp13 = tl.full([1, 1], 5120.0, tl.float32)
            tmp14 = (tmp7 / tmp13)
            tmp15 = tl.full([1, 1], 1e-06, tl.float32)
            tmp16 = tmp14 + tmp15
            tmp17 = libdevice.rsqrt(tmp16)
            tmp18 = tmp12 * tmp17
            tmp20 = tmp19.to(tl.float32)
            tmp21 = tl.full([1, 1], 1.0, tl.float32)
            tmp22 = tmp20 + tmp21
            tmp23 = tmp18 * tmp22
            tmp24 = tmp23.to(tl.float32)
            tl.store(out_ptr1 + (r0_1 + 10240*x0), tmp24, r0_mask & xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 5120
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_1
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x2 = xindex
        _tmp29 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_3 = r0_index
            tmp25 = tl.load(in_ptr3 + (r0_3 + 5120*x2), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp26 = tmp25.to(tl.float32)
            tmp27 = tmp26 * tmp26
            tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
            tmp30 = _tmp29 + tmp28
            _tmp29 = tl.where(r0_mask & xmask, tmp30, _tmp29)
        tmp29 = tl.sum(_tmp29, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_3 = r0_index
            tmp31 = tl.load(in_ptr3 + (r0_3 + 5120*x2), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp39 = tl.load(in_ptr4 + (r0_3), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp32 = tmp31.to(tl.float32)
            tmp33 = tl.full([1, 1], 5120.0, tl.float32)
            tmp34 = (tmp29 / tmp33)
            tmp35 = tl.full([1, 1], 1e-06, tl.float32)
            tmp36 = tmp34 + tmp35
            tmp37 = libdevice.rsqrt(tmp36)
            tmp38 = tmp32 * tmp37
            tmp40 = tmp39.to(tl.float32)
            tmp41 = tl.full([1, 1], 1.0, tl.float32)
            tmp42 = tmp40 + tmp41
            tmp43 = tmp38 * tmp42
            tmp44 = tmp43.to(tl.float32)
            tl.store(out_ptr3 + (r0_3 + 10240*x2), tmp44, r0_mask & xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((2048,), (1,), device='cuda:5', dtype=torch.int32)
    arg_1 = rand_strided((248320, 5120), (5120, 1), device='cuda:5', dtype=torch.bfloat16)
    arg_2 = rand_strided((5120,), (1,), device='cuda:5', dtype=torch.bfloat16)
    arg_3 = rand_strided((2048, 5120), (5120, 1), device='cuda:5', dtype=torch.bfloat16)
    arg_4 = rand_strided((5120,), (1,), device='cuda:5', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048, 5120), (10240, 1), device='cuda:5', dtype=torch.bfloat16)
    arg_6 = rand_strided((2048, 5120), (10240, 1), device='cuda:5', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, 2048, 2048,


def call(args):
    with torch.cuda._DeviceGuard(5):
        torch.cuda.set_device(5)
        raw_stream5 = get_raw_stream(5)
        triton_red_fused_0.run(*args, stream=raw_stream5)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(5):
        torch.cuda.set_device(5)
        return triton_red_fused_0.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device='cuda',rep=40)
    num_gb = 0.08391475200000001
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/b22fd1c8e7ce4fe9f4c0e37426b8bbabdbe68c2008131f5a3778813a84dc8880/inductor_cache/kl/ckl62mksqbqiqiiazh3jekfeos3o7njaqqrrtfh2lnagirqibdkz.py
# Topologically Sorted Source Nodes: [float_3, add_2, rms_norm_default_2, per_token_group_fp8_quant], Original ATen: [aten._to_copy, aten.add, vllm_ir.rms_norm, _C.per_token_group_fp8_quant]
# Source node to ATen node mapping:
#   add_2 => add_19
#   float_3 => convert_element_type_5
#   per_token_group_fp8_quant => per_token_group_fp8_quant_default
#   rms_norm_default_2 => add_tensor, convert_element_type_default, convert_element_type_default_1, mean_dim, mul_tensor, mul_tensor_1, pow_tensor_scalar, rsqrt_default
# Graph fragment:
#   %mm : Tensor "bf16[s47, 5120][5120, 1]cuda:5" = PlaceHolder[target=mm]
#   %buf6 : Tensor "f32[s47, 1][1, s47]cuda:5" = PlaceHolder[target=buf6]
#   %arg7_1 : Tensor "bf16[5120][1]cuda:5" = PlaceHolder[target=arg7_1]
#   %convert_element_type_5 : Tensor "f32[5120][1]cuda:5"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg7_1, torch.float32), kwargs = {})
#   %add_19 : Tensor "f32[5120][1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_5, 1.0), kwargs = {})
#   %convert_element_type_default : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm, torch.float32), kwargs = {})
#   %pow_tensor_scalar : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default, 2), kwargs = {})
#   %mean_dim : Tensor "f32[s47, 1][1, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar, [-1], True), kwargs = {})
#   %add_tensor : Tensor "f32[s47, 1][1, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim, 1e-06), kwargs = {})
#   %rsqrt_default : Tensor "f32[s47, 1][1, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor,), kwargs = {})
#   %mul_tensor : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default, %rsqrt_default), kwargs = {})
#   %mul_tensor_1 : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_tensor, %add_19), kwargs = {})
#   %convert_element_type_default_1 : Tensor "bf16[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_1, torch.bfloat16), kwargs = {})
#   %per_token_group_fp8_quant_default : [num_users=0] = call_function[target=torch.ops._C.per_token_group_fp8_quant.default](args = (%convert_element_type_default_1, %empty, %empty_1, 128, 1e-10, -448.0, 448.0, False, False, False), kwargs = {})
#   return %buf6,%buf9
triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1 = async_compile.triton('triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=5, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': set(), 'tiling_scores': {'x': 0, 'r0_': 62924800}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.04195328, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5120
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5120.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tl.full([1, 1], 1.0, tl.float32)
        tmp17 = tmp15 + tmp16
        tmp18 = tmp13 * tmp17
        tmp19 = tmp18.to(tl.float32)
        tl.store(out_ptr1 + (r0_1 + 5120*x0), tmp19, r0_mask & xmask)
''', device_str='cuda')


# Original path: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_qk_norm_rope.py:16
_fused_qk_rmsnorm_rope_gate_kernel_0 = async_compile.triton('_fused_qk_rmsnorm_rope_gate_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 4, 'num_stages': 2}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['num_q_heads', 'num_kv_heads', 'head_dim', 'rotary_dim', 'half_rotary', 'eps', 'norm_beta', 'INPUT_DTYPE', 'HEAD_BLOCK', 'ROT_HALF_BLOCK', 'HAS_PASS', 'HAS_MROPE', 'MROPE_SECTION_H', 'MROPE_SECTION_W'], 'kernel_name': '_fused_qk_rmsnorm_rope_gate_kernel_0', 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'q_gate_ptr': '*bf16', 'k_ptr': '*bf16', 'q_out_ptr': '*bf16', 'k_out_ptr': '*bf16', 'gate_out_ptr': '*bf16', 'q_weight_ptr': '*bf16', 'k_weight_ptr': '*bf16', 'cos_sin_cache_ptr': '*bf16', 'positions_ptr': '*i64', 'q_gate_stride_t': 'i32', 'k_stride_t': 'i32', 'q_out_stride_t': 'i32', 'k_out_stride_t': 'i32', 'gate_out_stride_t': 'i32', 'cache_stride_p': 'i32', 'positions_stride_m': 'i32', 'positions_stride_t': 'constexpr', 'num_q_heads': 'constexpr', 'num_kv_heads': 'constexpr', 'head_dim': 'constexpr', 'rotary_dim': 'constexpr', 'half_rotary': 'constexpr', 'eps': 'constexpr', 'norm_beta': 'constexpr', 'INPUT_DTYPE': 'constexpr', 'HEAD_BLOCK': 'constexpr', 'ROT_HALF_BLOCK': 'constexpr', 'HAS_PASS': 'constexpr', 'HAS_MROPE': 'constexpr', 'MROPE_SECTION_H': 'constexpr', 'MROPE_SECTION_W': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=5, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'positions_stride_t': 1, 'num_q_heads': 24, 'num_kv_heads': 4, 'head_dim': 256, 'rotary_dim': 64, 'half_rotary': 32, 'eps': 1e-06, 'norm_beta': 1.0, 'INPUT_DTYPE': triton.language.bfloat16, 'HEAD_BLOCK': 256, 'ROT_HALF_BLOCK': 32, 'HAS_PASS': True, 'HAS_MROPE': False, 'MROPE_SECTION_H': 0, 'MROPE_SECTION_W': 0}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_gate_stride_t,
    k_stride_t,
    q_out_stride_t,
    k_out_stride_t,
    gate_out_stride_t,
    cache_stride_p,
    positions_stride_m,
    positions_stride_t,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    eps: tl.constexpr,
    norm_beta: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    is_k = head >= num_q_heads
    local_head = tl.where(is_k, head - num_q_heads, head)

    if is_k:
        in_base = k_ptr + token * k_stride_t + local_head * head_dim
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + token * k_out_stride_t + local_head * head_dim
    else:
        in_base = q_gate_ptr + token * q_gate_stride_t + local_head * 2 * head_dim
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + token * q_out_stride_t + local_head * head_dim

    # --- RMSNorm: variance over the full head_dim ---
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < head_dim
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32) + norm_beta
    # Round-trip through INPUT_DTYPE so the RoPE input matches the bf16-storage
    # behavior of the unfused (qk_rmsnorm -> memory -> apply_rope) reference path.
    x_norm = (x * inv_rms * w).to(INPUT_DTYPE).to(tl.float32)

    # --- Pass-through tail [rotary_dim, head_dim): RMSNorm-only, no rotation ---
    # The rotary head [0, rotary_dim) will be overwritten by the RoPE store below.
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= rotary_dim)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # --- Partial RoPE on the first rotary_dim elements ---
    # Triton lacks easy sub-vector slicing of x_norm, so we recompute the
    # normalized rotary halves on a smaller block (next_pow2(half_rotary)).
    # The extra ~rotary_dim element reload hits L1, so the cost is negligible.
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < half_rotary
    x_rot1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    x_rot2 = tl.load(in_base + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    w_rot1 = (
        tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta
    )
    w_rot2 = (
        tl.load(w_ptr + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        + norm_beta
    )
    x_rot1 = (x_rot1 * inv_rms * w_rot1).to(INPUT_DTYPE).to(tl.float32)
    x_rot2 = (x_rot2 * inv_rms * w_rot2).to(INPUT_DTYPE).to(tl.float32)

    # Always use int64 for positions to avoid overflow in address computation.
    pos_t = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
    if HAS_MROPE:
        pos_h = tl.load(
            positions_ptr + positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        pos_w = tl.load(
            positions_ptr + 2 * positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        is_h = (rot_offs % 3 == 1) & (rot_offs < 3 * MROPE_SECTION_H)
        is_w = (rot_offs % 3 == 2) & (rot_offs < 3 * MROPE_SECTION_W)
        pos = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos_t))
    else:
        pos = pos_t
    cache_offset = pos * cache_stride_p
    cos = tl.load(
        cos_sin_cache_ptr + cache_offset + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_offset + half_rotary + rot_offs,
        mask=rot_mask,
        other=0.0,
    ).to(tl.float32)

    o1 = x_rot1 * cos - x_rot2 * sin
    o2 = x_rot2 * cos + x_rot1 * sin
    tl.store(out_base + rot_offs, o1, mask=rot_mask)
    tl.store(out_base + half_rotary + rot_offs, o2, mask=rot_mask)

    # --- Gate copy (q heads only, verbatim) ---
    if not is_k:
        gate_in_base = in_base + head_dim
        gate_out_base = gate_out_ptr + token * gate_out_stride_t + local_head * head_dim
        g = tl.load(gate_in_base + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out_base + head_offs, g, mask=head_mask)
''', device_str='cuda')

async_compile.wait(globals())
del async_compile

import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
with torch.cuda._DeviceGuard(5):
    raw_stream5 = get_raw_stream(5)
raw_stream5 = get_raw_stream(5)
arg0_1 = generate_example_value((2048,), (1,), 'cuda:5', torch.int32, 0, (2048,))
arg2_1 = generate_example_value((248320, 5120), (5120, 1), 'cuda:5', torch.bfloat16, 0, (248320, 5120))
arg3_1 = generate_example_value((5120,), (1,), 'cuda:5', torch.bfloat16, 0, (5120,))
arg5_1 = generate_example_value((2048, 5120), (5120, 1), 'cuda:5', torch.bfloat16, 0, (2048, 5120))
arg4_1 = generate_example_value((5120,), (1,), 'cuda:5', torch.bfloat16, 0, (5120,))
buf2 = generate_example_value((2048, 5120), (10240, 1), 'cuda:5', torch.bfloat16, 0, (2048, 5120))
buf3 = generate_example_value((2048, 5120), (10240, 1), 'cuda:5', torch.bfloat16, 0, (2048, 5120))
with torch.cuda._DeviceGuard(5):
    triton_red_fused_0.run(arg0_1, arg2_1, arg3_1, arg5_1, arg4_1, buf2, buf3, 2048, 2048, stream=raw_stream5)
del arg0_1, arg2_1, arg3_1, arg5_1, arg4_1, buf2, buf3

raw_stream5 = get_raw_stream(5)
buf5 = generate_example_value((2048, 5120), (5120, 1), 'cuda:5', torch.bfloat16, 0, (2048, 5120))
arg7_1 = generate_example_value((5120,), (1,), 'cuda:5', torch.bfloat16, 0, (5120,))
buf9 = generate_example_value((2048, 5120), (5120, 1), 'cuda:5', torch.bfloat16, 0, (2048, 5120))
with torch.cuda._DeviceGuard(5):
    triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1.run(buf5, arg7_1, buf9, 2048, 5120, stream=raw_stream5)
del buf5, arg7_1, buf9

raw_stream5 = get_raw_stream(5)
tmp_arg_0 = generate_example_value((2048, 12288), (14336, 1), 'cuda:5', torch.bfloat16, 0, (2048, 12288))
tmp_arg_1 = generate_example_value((2048, 1024), (14336, 1), 'cuda:5', torch.bfloat16, 12288, (2048, 1024))
buf15 = generate_example_value((2048, 6144), (6144, 1), 'cuda:5', torch.bfloat16, 0, (2048, 6144))
buf16 = generate_example_value((2048, 1024), (1024, 1), 'cuda:5', torch.bfloat16, 0, (2048, 1024))
buf17 = generate_example_value((2048, 6144), (6144, 1), 'cuda:5', torch.bfloat16, 0, (2048, 6144))
arg11_1 = generate_example_value((256,), (1,), 'cuda:5', torch.bfloat16, 0, (256,))
arg12_1 = generate_example_value((256,), (1,), 'cuda:5', torch.bfloat16, 0, (256,))
arg13_1 = generate_example_value((1048576, 64), (64, 1), 'cuda:5', torch.bfloat16, 0, (1048576, 64))
arg14_1 = generate_example_value((2048,), (1,), 'cuda:5', torch.int64, 0, (2048,))
with torch.cuda._DeviceGuard(5):
    _fused_qk_rmsnorm_rope_gate_kernel_0.run(tmp_arg_0, tmp_arg_1, buf15, buf16, buf17, arg11_1, arg12_1, arg13_1, arg14_1, 14336, 14336, 6144, 1024, 6144, 64, 0, 1, 2048, 28, 1, stream=raw_stream5)
del tmp_arg_0, tmp_arg_1, buf15, buf16, buf17, arg11_1, arg12_1, arg13_1, arg14_1

"""
# AOT ID: ['11_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._C._dynamo.guards import copy_if_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/b22fd1c8e7ce4fe9f4c0e37426b8bbabdbe68c2008131f5a3778813a84dc8880/inductor_cache/7a/c7azrcxhvndfnfejqjvnqcf6onn2d4r5sewvoldromhcbydz4ik6.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_red_fused_0 = async_compile.triton('triton_red_fused_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i32', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'out_ptr1': '*bf16', 'out_ptr3': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=5, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 2, 'min_blocks': None, 'autotune_grouping': True, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': False, 'xnumel_1': None}, 'kernel_name': 'triton_red_fused_0', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr3, xnumel_0, xnumel_1, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 5120
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_0
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x0 = xindex
        tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
        _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_1 = r0_index
            tmp1 = tmp0.to(tl.int64)
            tl.device_assert(((0 <= tmp1) & (tmp1 < 248320)) | ~(xmask), "index out of bounds: 0 <= tmp1 < 248320")
            tmp3 = tl.load(in_ptr1 + (r0_1 + 5120*tmp1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp4 = tmp3.to(tl.float32)
            tmp5 = tmp4 * tmp4
            tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
            tmp8 = _tmp7 + tmp6
            _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
        tmp7 = tl.sum(_tmp7, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_1 = r0_index
            tmp19 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp9 = tmp0.to(tl.int64)
            tl.device_assert(((0 <= tmp9) & (tmp9 < 248320)) | ~(xmask), "index out of bounds: 0 <= tmp9 < 248320")
            tmp11 = tl.load(in_ptr1 + (r0_1 + 5120*tmp9), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp12 = tmp11.to(tl.float32)
            tmp13 = tl.full([1, 1], 5120.0, tl.float32)
            tmp14 = (tmp7 / tmp13)
            tmp15 = tl.full([1, 1], 1e-06, tl.float32)
            tmp16 = tmp14 + tmp15
            tmp17 = libdevice.rsqrt(tmp16)
            tmp18 = tmp12 * tmp17
            tmp20 = tmp19.to(tl.float32)
            tmp21 = tl.full([1, 1], 1.0, tl.float32)
            tmp22 = tmp20 + tmp21
            tmp23 = tmp18 * tmp22
            tmp24 = tmp23.to(tl.float32)
            tl.store(out_ptr1 + (r0_1 + 10240*x0), tmp24, r0_mask & xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 5120
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_1
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x2 = xindex
        _tmp29 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_3 = r0_index
            tmp25 = tl.load(in_ptr3 + (r0_3 + 5120*x2), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp26 = tmp25.to(tl.float32)
            tmp27 = tmp26 * tmp26
            tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
            tmp30 = _tmp29 + tmp28
            _tmp29 = tl.where(r0_mask & xmask, tmp30, _tmp29)
        tmp29 = tl.sum(_tmp29, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_3 = r0_index
            tmp31 = tl.load(in_ptr3 + (r0_3 + 5120*x2), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp39 = tl.load(in_ptr4 + (r0_3), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp32 = tmp31.to(tl.float32)
            tmp33 = tl.full([1, 1], 5120.0, tl.float32)
            tmp34 = (tmp29 / tmp33)
            tmp35 = tl.full([1, 1], 1e-06, tl.float32)
            tmp36 = tmp34 + tmp35
            tmp37 = libdevice.rsqrt(tmp36)
            tmp38 = tmp32 * tmp37
            tmp40 = tmp39.to(tl.float32)
            tmp41 = tl.full([1, 1], 1.0, tl.float32)
            tmp42 = tmp40 + tmp41
            tmp43 = tmp38 * tmp42
            tmp44 = tmp43.to(tl.float32)
            tl.store(out_ptr3 + (r0_3 + 10240*x2), tmp44, r0_mask & xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((2048,), (1,), device='cuda:5', dtype=torch.int32)
    arg_1 = rand_strided((248320, 5120), (5120, 1), device='cuda:5', dtype=torch.bfloat16)
    arg_2 = rand_strided((5120,), (1,), device='cuda:5', dtype=torch.bfloat16)
    arg_3 = rand_strided((2048, 5120), (5120, 1), device='cuda:5', dtype=torch.bfloat16)
    arg_4 = rand_strided((5120,), (1,), device='cuda:5', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048, 5120), (10240, 1), device='cuda:5', dtype=torch.bfloat16)
    arg_6 = rand_strided((2048, 5120), (10240, 1), device='cuda:5', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, 2048, 2048,


def call(args):
    with torch.cuda._DeviceGuard(5):
        torch.cuda.set_device(5)
        raw_stream5 = get_raw_stream(5)
        triton_red_fused_0.run(*args, stream=raw_stream5)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(5):
        torch.cuda.set_device(5)
        return triton_red_fused_0.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device='cuda',rep=40)
    num_gb = 0.08391475200000001
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/b22fd1c8e7ce4fe9f4c0e37426b8bbabdbe68c2008131f5a3778813a84dc8880/inductor_cache/kl/ckl62mksqbqiqiiazh3jekfeos3o7njaqqrrtfh2lnagirqibdkz.py
# Topologically Sorted Source Nodes: [float_3, add_2, rms_norm_default_2, per_token_group_fp8_quant], Original ATen: [aten._to_copy, aten.add, vllm_ir.rms_norm, _C.per_token_group_fp8_quant]
# Source node to ATen node mapping:
#   add_2 => add_19
#   float_3 => convert_element_type_5
#   per_token_group_fp8_quant => per_token_group_fp8_quant_default
#   rms_norm_default_2 => add_tensor, convert_element_type_default, convert_element_type_default_1, mean_dim, mul_tensor, mul_tensor_1, pow_tensor_scalar, rsqrt_default
# Graph fragment:
#   %mm : Tensor "bf16[s47, 5120][5120, 1]cuda:5" = PlaceHolder[target=mm]
#   %buf6 : Tensor "f32[s47, 1][1, s47]cuda:5" = PlaceHolder[target=buf6]
#   %arg7_1 : Tensor "bf16[5120][1]cuda:5" = PlaceHolder[target=arg7_1]
#   %convert_element_type_5 : Tensor "f32[5120][1]cuda:5"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg7_1, torch.float32), kwargs = {})
#   %add_19 : Tensor "f32[5120][1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_5, 1.0), kwargs = {})
#   %convert_element_type_default : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mm, torch.float32), kwargs = {})
#   %pow_tensor_scalar : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default, 2), kwargs = {})
#   %mean_dim : Tensor "f32[s47, 1][1, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar, [-1], True), kwargs = {})
#   %add_tensor : Tensor "f32[s47, 1][1, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim, 1e-06), kwargs = {})
#   %rsqrt_default : Tensor "f32[s47, 1][1, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor,), kwargs = {})
#   %mul_tensor : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default, %rsqrt_default), kwargs = {})
#   %mul_tensor_1 : Tensor "f32[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_tensor, %add_19), kwargs = {})
#   %convert_element_type_default_1 : Tensor "bf16[s47, 5120][5120, 1]cuda:5"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_1, torch.bfloat16), kwargs = {})
#   %per_token_group_fp8_quant_default : [num_users=0] = call_function[target=torch.ops._C.per_token_group_fp8_quant.default](args = (%convert_element_type_default_1, %empty, %empty_1, 128, 1e-10, -448.0, 448.0, False, False, False), kwargs = {})
#   return %buf6,%buf9
triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1 = async_compile.triton('triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=5, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': set(), 'tiling_scores': {'x': 0, 'r0_': 62924800}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.04195328, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5120
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5120.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tl.full([1, 1], 1.0, tl.float32)
        tmp17 = tmp15 + tmp16
        tmp18 = tmp13 * tmp17
        tmp19 = tmp18.to(tl.float32)
        tl.store(out_ptr1 + (r0_1 + 5120*x0), tmp19, r0_mask & xmask)
''', device_str='cuda')


# Original path: /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_qk_norm_rope.py:16
_fused_qk_rmsnorm_rope_gate_kernel_0 = async_compile.triton('_fused_qk_rmsnorm_rope_gate_kernel', '''

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[{'num_warps': 4, 'num_stages': 2}],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['num_q_heads', 'num_kv_heads', 'head_dim', 'rotary_dim', 'half_rotary', 'eps', 'norm_beta', 'INPUT_DTYPE', 'HEAD_BLOCK', 'ROT_HALF_BLOCK', 'HAS_PASS', 'HAS_MROPE', 'MROPE_SECTION_H', 'MROPE_SECTION_W'], 'kernel_name': '_fused_qk_rmsnorm_rope_gate_kernel_0', 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'q_gate_ptr': '*bf16', 'k_ptr': '*bf16', 'q_out_ptr': '*bf16', 'k_out_ptr': '*bf16', 'gate_out_ptr': '*bf16', 'q_weight_ptr': '*bf16', 'k_weight_ptr': '*bf16', 'cos_sin_cache_ptr': '*bf16', 'positions_ptr': '*i64', 'q_gate_stride_t': 'i32', 'k_stride_t': 'i32', 'q_out_stride_t': 'i32', 'k_out_stride_t': 'i32', 'gate_out_stride_t': 'i32', 'cache_stride_p': 'i32', 'positions_stride_m': 'i32', 'positions_stride_t': 'constexpr', 'num_q_heads': 'constexpr', 'num_kv_heads': 'constexpr', 'head_dim': 'constexpr', 'rotary_dim': 'constexpr', 'half_rotary': 'constexpr', 'eps': 'constexpr', 'norm_beta': 'constexpr', 'INPUT_DTYPE': 'constexpr', 'HEAD_BLOCK': 'constexpr', 'ROT_HALF_BLOCK': 'constexpr', 'HAS_PASS': 'constexpr', 'HAS_MROPE': 'constexpr', 'MROPE_SECTION_H': 'constexpr', 'MROPE_SECTION_W': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=5, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'positions_stride_t': 1, 'num_q_heads': 24, 'num_kv_heads': 4, 'head_dim': 256, 'rotary_dim': 64, 'half_rotary': 32, 'eps': 1e-06, 'norm_beta': 1.0, 'INPUT_DTYPE': triton.language.bfloat16, 'HEAD_BLOCK': 256, 'ROT_HALF_BLOCK': 32, 'HAS_PASS': True, 'HAS_MROPE': False, 'MROPE_SECTION_H': 0, 'MROPE_SECTION_W': 0}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_gate_stride_t,
    k_stride_t,
    q_out_stride_t,
    k_out_stride_t,
    gate_out_stride_t,
    cache_stride_p,
    positions_stride_m,
    positions_stride_t,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    half_rotary: tl.constexpr,
    eps: tl.constexpr,
    norm_beta: tl.constexpr,
    INPUT_DTYPE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    is_k = head >= num_q_heads
    local_head = tl.where(is_k, head - num_q_heads, head)

    if is_k:
        in_base = k_ptr + token * k_stride_t + local_head * head_dim
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + token * k_out_stride_t + local_head * head_dim
    else:
        in_base = q_gate_ptr + token * q_gate_stride_t + local_head * 2 * head_dim
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + token * q_out_stride_t + local_head * head_dim

    # --- RMSNorm: variance over the full head_dim ---
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < head_dim
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / head_dim
    inv_rms = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32) + norm_beta
    # Round-trip through INPUT_DTYPE so the RoPE input matches the bf16-storage
    # behavior of the unfused (qk_rmsnorm -> memory -> apply_rope) reference path.
    x_norm = (x * inv_rms * w).to(INPUT_DTYPE).to(tl.float32)

    # --- Pass-through tail [rotary_dim, head_dim): RMSNorm-only, no rotation ---
    # The rotary head [0, rotary_dim) will be overwritten by the RoPE store below.
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= rotary_dim)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # --- Partial RoPE on the first rotary_dim elements ---
    # Triton lacks easy sub-vector slicing of x_norm, so we recompute the
    # normalized rotary halves on a smaller block (next_pow2(half_rotary)).
    # The extra ~rotary_dim element reload hits L1, so the cost is negligible.
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < half_rotary
    x_rot1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    x_rot2 = tl.load(in_base + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    w_rot1 = (
        tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32) + norm_beta
    )
    w_rot2 = (
        tl.load(w_ptr + half_rotary + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
        + norm_beta
    )
    x_rot1 = (x_rot1 * inv_rms * w_rot1).to(INPUT_DTYPE).to(tl.float32)
    x_rot2 = (x_rot2 * inv_rms * w_rot2).to(INPUT_DTYPE).to(tl.float32)

    # Always use int64 for positions to avoid overflow in address computation.
    pos_t = tl.load(positions_ptr + token * positions_stride_t).to(tl.int64)
    if HAS_MROPE:
        pos_h = tl.load(
            positions_ptr + positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        pos_w = tl.load(
            positions_ptr + 2 * positions_stride_m + token * positions_stride_t
        ).to(tl.int64)
        is_h = (rot_offs % 3 == 1) & (rot_offs < 3 * MROPE_SECTION_H)
        is_w = (rot_offs % 3 == 2) & (rot_offs < 3 * MROPE_SECTION_W)
        pos = tl.where(is_h, pos_h, tl.where(is_w, pos_w, pos_t))
    else:
        pos = pos_t
    cache_offset = pos * cache_stride_p
    cos = tl.load(
        cos_sin_cache_ptr + cache_offset + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_offset + half_rotary + rot_offs,
        mask=rot_mask,
        other=0.0,
    ).to(tl.float32)

    o1 = x_rot1 * cos - x_rot2 * sin
    o2 = x_rot2 * cos + x_rot1 * sin
    tl.store(out_base + rot_offs, o1, mask=rot_mask)
    tl.store(out_base + half_rotary + rot_offs, o2, mask=rot_mask)

    # --- Gate copy (q heads only, verbatim) ---
    if not is_k:
        gate_in_base = in_base + head_dim
        gate_out_base = gate_out_ptr + token * gate_out_stride_t + local_head * head_dim
        g = tl.load(gate_in_base + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out_base + head_offs, g, mask=head_mask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1 = args
        args.clear()
        s72 = arg1_1
        s47 = arg8_1
        s80 = s47
        assert_size_stride(arg0_1, (s47, ), (1, ), 'input')
        assert_size_stride(arg2_1, (248320, 5120), (5120, 1), 'input')
        assert_size_stride(arg3_1, (5120, ), (1, ), 'input')
        assert_size_stride(arg5_1, (s47, 5120), (5120, 1), 'input')
        assert_size_stride(arg4_1, (5120, ), (1, ), 'input')
        with torch.cuda._DeviceGuard(5):
            torch.cuda.set_device(5)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg2_1 = copy_if_misaligned(arg2_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            buf4 = empty_strided_cuda((s47, 10240), (10240, 1), torch.bfloat16)
            buf2 = reinterpret_tensor(buf4, (s47, 5120), (10240, 1), 0)  # alias
            buf3 = reinterpret_tensor(buf4, (s47, 5120), (10240, 1), 5120)  # alias
            # Unsorted Source Nodes: [], Original ATen: []
            raw_stream5 = get_raw_stream(5)
            triton_red_fused_0.run(arg0_1, arg2_1, arg3_1, arg5_1, arg4_1, buf2, buf3, s47, s47, stream=raw_stream5)
            del arg0_1
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (5120, 10240), (10240, 1), 'input')
            del buf2
            del buf3
            arg6_1 = copy_if_misaligned(arg6_1)
            buf5 = empty_strided_cuda((s47, 5120), (5120, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.t, aten.mm]
            extern_kernels.mm(buf4, reinterpret_tensor(arg6_1, (10240, 5120), (1, 10240), 0), out=buf5)
            del arg6_1
            del buf4
            assert_size_stride(arg7_1, (5120, ), (1, ), 'input')
            arg7_1 = copy_if_misaligned(arg7_1)
            buf9 = empty_strided_cuda((s47, 5120), (5120, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [float_3, add_2, rms_norm_default_2, per_token_group_fp8_quant], Original ATen: [aten._to_copy, aten.add, vllm_ir.rms_norm, _C.per_token_group_fp8_quant]
            raw_stream5 = get_raw_stream(5)
            triton_red_fused__to_copy_add_per_token_group_fp8_quant_rms_norm_1.run(buf5, arg7_1, buf9, s47, 5120, stream=raw_stream5)
            del arg7_1
            buf7 = empty_strided_cuda((s47, 5120), (5120, 1), torch.float8_e4m3fn)
            buf8 = empty_strided_cuda((s47, 40), (40, 1), torch.float32)
            # Topologically Sorted Source Nodes: [float_3, add_2, rms_norm_default_2, per_token_group_fp8_quant], Original ATen: [aten._to_copy, aten.add, vllm_ir.rms_norm, _C.per_token_group_fp8_quant]
            torch.ops._C.per_token_group_fp8_quant.default(buf9, buf7, buf8, 128, 1e-10, -448.0, 448.0, False, False, False)
            del buf9
            assert_size_stride(arg9_1, (14336, 5120), (5120, 1), 'input')
            assert_size_stride(arg10_1, (112, 40), (40, 1), 'input')
            arg9_1 = copy_if_misaligned(arg9_1)
            arg10_1 = copy_if_misaligned(arg10_1)
            # Topologically Sorted Source Nodes: [w8a8_triton_block_scaled_mm_func], Original ATen: [vllm.w8a8_triton_block_scaled_mm_func]
            buf13 = torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default(buf7, arg9_1, buf8, arg10_1, [128, 128], torch.bfloat16)
            del arg10_1
            del arg9_1
            del buf7
            del buf8
            buf14 = buf13
            assert_size_stride(buf14, (s47, 14336), (14336, 1), 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            assert_alignment(buf14, 16, 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            del buf13
            buf15 = empty_strided_cuda((s47, 6144), (6144, 1), torch.bfloat16)
            buf16 = empty_strided_cuda((s47, 1024), (1024, 1), torch.bfloat16)
            buf17 = empty_strided_cuda((s47, 6144), (6144, 1), torch.bfloat16)
            assert_size_stride(arg11_1, (256, ), (1, ), 'input')
            assert_size_stride(arg12_1, (256, ), (1, ), 'input')
            assert_size_stride(arg13_1, (1048576, 64), (64, 1), 'input')
            assert_size_stride(arg14_1, (s47, ), (1, ), 'input')
            arg11_1 = copy_if_misaligned(arg11_1)
            arg12_1 = copy_if_misaligned(arg12_1)
            arg13_1 = copy_if_misaligned(arg13_1)
            arg14_1 = copy_if_misaligned(arg14_1)
            # Topologically Sorted Source Nodes: [split, triton_kernel_wrapper_mutation], Original ATen: [aten.split_with_sizes]
            raw_stream5 = get_raw_stream(5)
            _fused_qk_rmsnorm_rope_gate_kernel_0.run(reinterpret_tensor(buf14, (s47, 12288), (14336, 1), 0), reinterpret_tensor(buf14, (s47, 1024), (14336, 1), 12288), buf15, buf16, buf17, arg11_1, arg12_1, arg13_1, arg14_1, 14336, 14336, 6144, 1024, 6144, 64, 0, 1, s47, 28, 1, stream=raw_stream5)
            del arg11_1
            del arg12_1
            del arg13_1
            del arg14_1
            buf21 = empty_strided_cuda((s47, 6144), (6144, 1), torch.bfloat16)
        return (reinterpret_tensor(buf16, (s47, 4, 256), (1024, 256, 1), 0), reinterpret_tensor(buf14, (s47, 4, 256), (14336, 256, 1), 13312), reinterpret_tensor(buf15, (s47, 24, 256), (6144, 256, 1), 0), reinterpret_tensor(buf21, (s47, 24, 256), (6144, 256, 1), 0), buf17, buf5, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2048, ), (1, ), device='cuda:5', dtype=torch.int32)
    arg1_1 = 2048
    arg2_1 = rand_strided((248320, 5120), (5120, 1), device='cuda:5', dtype=torch.bfloat16)
    arg3_1 = rand_strided((5120, ), (1, ), device='cuda:5', dtype=torch.bfloat16)
    arg4_1 = rand_strided((5120, ), (1, ), device='cuda:5', dtype=torch.bfloat16)
    arg5_1 = rand_strided((2048, 5120), (5120, 1), device='cuda:5', dtype=torch.bfloat16)
    arg6_1 = rand_strided((5120, 10240), (10240, 1), device='cuda:5', dtype=torch.bfloat16)
    arg7_1 = rand_strided((5120, ), (1, ), device='cuda:5', dtype=torch.bfloat16)
    arg8_1 = 2048
    arg9_1 = rand_strided((14336, 5120), (5120, 1), device='cuda:5', dtype=torch.float8_e4m3fn)
    arg10_1 = rand_strided((112, 40), (40, 1), device='cuda:5', dtype=torch.float32)
    arg11_1 = rand_strided((256, ), (1, ), device='cuda:5', dtype=torch.bfloat16)
    arg12_1 = rand_strided((256, ), (1, ), device='cuda:5', dtype=torch.bfloat16)
    arg13_1 = rand_strided((1048576, 64), (64, 1), device='cuda:5', dtype=torch.bfloat16)
    arg14_1 = rand_strided((2048, ), (1, ), device='cuda:5', dtype=torch.int64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
