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


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/3b9947664a7f11210eb529e4e3a82c3c6357ebddbf5fcafa040ea2a5e1f84886/inductor_cache/gd/cgdagsp4auonxhlgw2fgbnr2tcppkbav3wmmjslfkob5mwrxj4kb.py
# Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_1, marlin_gemm_1], Original ATen: [vllm_ir.rms_norm, aten.add, _C.marlin_gemm]
# Source node to ATen node mapping:
#   add => add_18
#   marlin_gemm_1 => marlin_gemm_1
#   rms_norm_default => add_tensor_3, convert_element_type_default_6, convert_element_type_default_7, mean_dim_3, mul_tensor_6, mul_tensor_7, pow_tensor_scalar_3, rsqrt_default_3
#   rms_norm_default_1 => add_tensor_2, convert_element_type_default_4, convert_element_type_default_5, mean_dim_2, mul_tensor_4, mul_tensor_5, pow_tensor_scalar_2, rsqrt_default_2
# Graph fragment:
#   %all_reduce : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=all_reduce]
#   %buf4 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf4]
#   %arg6_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=arg7_1]
#   %buf5 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf5]
#   %arg8_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg8_1]
#   %convert_element_type_default_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%all_reduce, torch.float32), kwargs = {})
#   %pow_tensor_scalar_3 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_6, 2), kwargs = {})
#   %mean_dim_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_3, [-1], True), kwargs = {})
#   %add_tensor_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_3, 1e-06), kwargs = {})
#   %rsqrt_default_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_3,), kwargs = {})
#   %mul_tensor_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_6, %rsqrt_default_3), kwargs = {})
#   %convert_element_type_default_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_6, torch.bfloat16), kwargs = {})
#   %mul_tensor_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_7, %arg6_1), kwargs = {})
#   %add_18 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_7, %arg7_1), kwargs = {})
#   %convert_element_type_default_4 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_18, torch.float32), kwargs = {})
#   %pow_tensor_scalar_2 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_4, 2), kwargs = {})
#   %mean_dim_2 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_2, [-1], True), kwargs = {})
#   %add_tensor_2 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_2, 1e-06), kwargs = {})
#   %rsqrt_default_2 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_2,), kwargs = {})
#   %mul_tensor_4 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_4, %rsqrt_default_2), kwargs = {})
#   %convert_element_type_default_5 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_4, torch.bfloat16), kwargs = {})
#   %mul_tensor_5 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_5, %arg8_1), kwargs = {})
#   %marlin_gemm_1 : Tensor "bf16[s26, 21504][21504, 1]cuda:4"[num_users=2] = call_function[target=torch.ops._C.marlin_gemm.default](args = (%mul_tensor_5, None, %arg9_1, None, %arg10_1, None, None, %arg11_1, %arg12_1, 1125899907892224, %arg1_1, 21504, 5376, False, True, False), kwargs = {})
#   return %buf4,%buf5,%buf6
triton_red_fused_add_marlin_gemm_rms_norm_0 = async_compile.triton('triton_red_fused_add_marlin_gemm_rms_norm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'out_ptr0': '*fp32', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=4, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_marlin_gemm_rms_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': set(), 'tiling_scores': {'x': 19968, 'r0_': 107369472}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.080542464, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_marlin_gemm_rms_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5376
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
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp4, xmask)
    _tmp22 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp17 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5376.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp14 = tmp13.to(tl.float32)
        tmp16 = tmp14 * tmp15
        tmp18 = tmp16 + tmp17
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp19 * tmp19
        tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
        tmp23 = _tmp22 + tmp21
        _tmp22 = tl.where(r0_mask & xmask, tmp23, _tmp22)
    tmp22 = tl.sum(_tmp22, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp24 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp33 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp35 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp43 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp25 = tmp24.to(tl.float32)
        tmp26 = tl.full([1, 1], 5376.0, tl.float32)
        tmp27 = (tmp4 / tmp26)
        tmp28 = tl.full([1, 1], 1e-06, tl.float32)
        tmp29 = tmp27 + tmp28
        tmp30 = libdevice.rsqrt(tmp29)
        tmp31 = tmp25 * tmp30
        tmp32 = tmp31.to(tl.float32)
        tmp34 = tmp32 * tmp33
        tmp36 = tmp34 + tmp35
        tmp37 = tmp36.to(tl.float32)
        tmp38 = (tmp22 / tmp26)
        tmp39 = tmp38 + tmp28
        tmp40 = libdevice.rsqrt(tmp39)
        tmp41 = tmp37 * tmp40
        tmp42 = tmp41.to(tl.float32)
        tmp44 = tmp42 * tmp43
        tl.store(out_ptr2 + (r0_1 + 5376*x0), tmp44, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/3b9947664a7f11210eb529e4e3a82c3c6357ebddbf5fcafa040ea2a5e1f84886/inductor_cache/yo/cyoc235qzslpztbkgvoexeprkpaqyx3gziyixfkosxhwuxr34mqs.py
# Topologically Sorted Source Nodes: [getitem, gelu, getitem_1, mul, marlin_gemm_2], Original ATen: [aten.slice, aten.gelu, aten.mul, _C.marlin_gemm]
# Source node to ATen node mapping:
#   gelu => add_37, add_38, convert_element_type, convert_element_type_1, mul_36, mul_37, mul_38, mul_39, mul_40, mul_41, tanh
#   getitem => slice_1
#   getitem_1 => slice_2
#   marlin_gemm_2 => marlin_gemm_2
#   mul => mul_46
# Graph fragment:
#   %marlin_gemm_1 : Tensor "bf16[s26, 21504][21504, 1]cuda:4" = PlaceHolder[target=marlin_gemm_1]
#   %slice_1 : Tensor "bf16[s26, 10752][21504, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%marlin_gemm_1, 1, 0, 10752), kwargs = {})
#   %convert_element_type : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%slice_1, torch.float32), kwargs = {})
#   %mul_40 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, 0.5), kwargs = {})
#   %mul_36 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %convert_element_type), kwargs = {})
#   %mul_37 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %convert_element_type), kwargs = {})
#   %mul_38 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_37, 0.044715), kwargs = {})
#   %add_37 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, %mul_38), kwargs = {})
#   %mul_39 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_37, 0.7978845608028654), kwargs = {})
#   %tanh : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%mul_39,), kwargs = {})
#   %add_38 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tanh, 1), kwargs = {})
#   %mul_41 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %add_38), kwargs = {})
#   %convert_element_type_1 : Tensor "bf16[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_41, torch.bfloat16), kwargs = {})
#   %slice_2 : Tensor "bf16[s26, 10752][21504, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%marlin_gemm_1, 1, 10752, 9223372036854775807), kwargs = {})
#   %mul_46 : Tensor "bf16[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_1, %slice_2), kwargs = {})
#   %marlin_gemm_2 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops._C.marlin_gemm.default](args = (%mul_46, None, %arg13_1, None, %arg14_1, None, None, %arg15_1, %arg16_1, 1125899907892224, %arg1_1, 5376, 10752, False, True, False), kwargs = {})
#   return %buf9
triton_poi_fused_gelu_marlin_gemm_mul_slice_1 = async_compile.triton('triton_poi_fused_gelu_marlin_gemm_mul_slice_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=4, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_gelu_marlin_gemm_mul_slice_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 214695936}, 'kernel_num_gb': 0.161021952, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_gelu_marlin_gemm_mul_slice_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 10752)
    x1 = xindex // 10752
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 21504*x1), xmask).to(tl.float32)
    tmp16 = tl.load(in_ptr0 + (10752 + x0 + 21504*x1), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.full([1], 0.5, tl.float32)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp1 * tmp1
    tmp5 = tmp4 * tmp1
    tmp6 = tl.full([1], 0.044715, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp1 + tmp7
    tmp9 = tl.full([1], 0.7978845608028654, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = libdevice.tanh(tmp10)
    tmp12 = tl.full([1], 1.0, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp3 * tmp13
    tmp15 = tmp14.to(tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/3b9947664a7f11210eb529e4e3a82c3c6357ebddbf5fcafa040ea2a5e1f84886/inductor_cache/pv/cpvt7kqs7mdeftsmdoebn53d54rf45ioxs7stax5x6ljlsavwdel.py
# Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_2, add_1, mul_1, rms_norm_default_3], Original ATen: [vllm_ir.rms_norm, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add => add_18
#   add_1 => add_63
#   mul_1 => mul_67
#   rms_norm_default => add_tensor_3, convert_element_type_default_6, convert_element_type_default_7, mean_dim_3, mul_tensor_6, mul_tensor_7, pow_tensor_scalar_3, rsqrt_default_3
#   rms_norm_default_2 => add_tensor_1, convert_element_type_default_2, convert_element_type_default_3, mean_dim_1, mul_tensor_2, mul_tensor_3, pow_tensor_scalar_1, rsqrt_default_1
#   rms_norm_default_3 => add_tensor, convert_element_type_default, convert_element_type_default_1, mean_dim, mul_tensor, mul_tensor_1, pow_tensor_scalar, rsqrt_default
# Graph fragment:
#   %all_reduce_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=all_reduce_1]
#   %buf14 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf14]
#   %arg17_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg17_1]
#   %all_reduce : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=all_reduce]
#   %buf4 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf4]
#   %arg6_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=arg7_1]
#   %arg18_1 : Tensor "bf16[1][1]cuda:4" = PlaceHolder[target=arg18_1]
#   %convert_element_type_default : Tensor "f32[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=convert_element_type_default]
#   %buf16 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf16]
#   %arg19_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg19_1]
#   %convert_element_type_default_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%all_reduce, torch.float32), kwargs = {})
#   %pow_tensor_scalar_3 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_6, 2), kwargs = {})
#   %mean_dim_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_3, [-1], True), kwargs = {})
#   %add_tensor_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_3, 1e-06), kwargs = {})
#   %rsqrt_default_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_3,), kwargs = {})
#   %mul_tensor_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_6, %rsqrt_default_3), kwargs = {})
#   %convert_element_type_default_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_6, torch.bfloat16), kwargs = {})
#   %mul_tensor_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_7, %arg6_1), kwargs = {})
#   %add_18 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_7, %arg7_1), kwargs = {})
#   %convert_element_type_default_2 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%all_reduce_1, torch.float32), kwargs = {})
#   %pow_tensor_scalar_1 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_2, 2), kwargs = {})
#   %mean_dim_1 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_1, [-1], True), kwargs = {})
#   %add_tensor_1 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_1, 1e-06), kwargs = {})
#   %rsqrt_default_1 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_1,), kwargs = {})
#   %mul_tensor_2 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_2, %rsqrt_default_1), kwargs = {})
#   %convert_element_type_default_3 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_2, torch.bfloat16), kwargs = {})
#   %mul_tensor_3 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_3, %arg17_1), kwargs = {})
#   %add_63 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_3, %add_18), kwargs = {})
#   %mul_67 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_63, %arg18_1), kwargs = {})
#   %convert_element_type_default : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_67, torch.float32), kwargs = {})
#   %pow_tensor_scalar : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default, 2), kwargs = {})
#   %mean_dim : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar, [-1], True), kwargs = {})
#   %add_tensor : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim, 1e-06), kwargs = {})
#   %rsqrt_default : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor,), kwargs = {})
#   %mul_tensor : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default, %rsqrt_default), kwargs = {})
#   %convert_element_type_default_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor, torch.bfloat16), kwargs = {})
#   %mul_tensor_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_1, %arg19_1), kwargs = {})
#   return %buf14,%convert_element_type_default,%buf16,%mul_tensor_1
triton_red_fused_add_mul_rms_norm_2 = async_compile.triton('triton_red_fused_add_mul_rms_norm_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'in_ptr6': '*bf16', 'in_ptr7': '*bf16', 'out_ptr1': '*fp32', 'out_ptr3': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=4, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_mul_rms_norm_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': set(), 'tiling_scores': {'x': 9984, 'r0_': 134217216}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.161064194, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_mul_rms_norm_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr1, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5376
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
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tmp19 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr6 + (0)).to(tl.float32)
    tmp31 = tl.broadcast_to(tmp30, [1, 1])
    _tmp36 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp17 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp25 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp27 = tl.load(in_ptr5 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5376.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp14 = tmp13.to(tl.float32)
        tmp16 = tmp14 * tmp15
        tmp18 = tmp17.to(tl.float32)
        tmp20 = (tmp19 / tmp8)
        tmp21 = tmp20 + tmp10
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp18 * tmp22
        tmp24 = tmp23.to(tl.float32)
        tmp26 = tmp24 * tmp25
        tmp28 = tmp26 + tmp27
        tmp29 = tmp16 + tmp28
        tmp32 = tmp29 * tmp31
        tmp33 = tmp32.to(tl.float32)
        tmp34 = tmp33 * tmp33
        tmp35 = tl.broadcast_to(tmp34, [XBLOCK, R0_BLOCK])
        tmp37 = _tmp36 + tmp35
        _tmp36 = tl.where(r0_mask & xmask, tmp37, _tmp36)
        tl.store(out_ptr1 + (r0_1 + 5376*x0), tmp33, r0_mask & xmask)
    tmp36 = tl.sum(_tmp36, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp38 = tl.load(out_ptr1 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp46 = tl.load(in_ptr7 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp39 = tl.full([1, 1], 5376.0, tl.float32)
        tmp40 = (tmp36 / tmp39)
        tmp41 = tl.full([1, 1], 1e-06, tl.float32)
        tmp42 = tmp40 + tmp41
        tmp43 = libdevice.rsqrt(tmp42)
        tmp44 = tmp38 * tmp43
        tmp45 = tmp44.to(tl.float32)
        tmp47 = tmp45 * tmp46
        tl.store(out_ptr3 + (r0_1 + 5376*x0), tmp47, r0_mask & xmask)
''', device_str='cuda')

async_compile.wait(globals())
del async_compile

import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
with torch.cuda._DeviceGuard(4):
    raw_stream4 = get_raw_stream(4)
raw_stream4 = get_raw_stream(4)
buf3 = generate_example_value((2496, 5376), (5376, 1), 'cuda:4', torch.bfloat16, 0, (2496, 5376))
arg6_1 = generate_example_value((5376,), (1,), 'cuda:4', torch.bfloat16, 0, (5376,))
arg7_1 = generate_example_value((2496, 5376), (5376, 1), 'cuda:4', torch.bfloat16, 0, (2496, 5376))
arg8_1 = generate_example_value((5376,), (1,), 'cuda:4', torch.bfloat16, 0, (5376,))
buf4 = generate_example_value((2496, 1), (1, 2496), 'cuda:4', torch.float32, 0, (2496, 1))
buf6 = generate_example_value((2496, 5376), (5376, 1), 'cuda:4', torch.bfloat16, 0, (2496, 5376))
with torch.cuda._DeviceGuard(4):
    triton_red_fused_add_marlin_gemm_rms_norm_0.run(buf3, arg6_1, arg7_1, arg8_1, buf4, buf6, 2496, 5376, stream=raw_stream4)
del arg8_1, buf6

raw_stream4 = get_raw_stream(4)
buf8 = generate_example_value((2496, 21504), (21504, 1), 'cuda:4', torch.bfloat16, 0, (2496, 21504))
buf9 = generate_example_value((2496, 10752), (10752, 1), 'cuda:4', torch.bfloat16, 0, (2496, 10752))
with torch.cuda._DeviceGuard(4):
    triton_poi_fused_gelu_marlin_gemm_mul_slice_1.run(buf8, buf9, 26836992, stream=raw_stream4)
del buf8, buf9

raw_stream4 = get_raw_stream(4)
buf13 = generate_example_value((2496, 5376), (5376, 1), 'cuda:4', torch.bfloat16, 0, (2496, 5376))
arg17_1 = generate_example_value((5376,), (1,), 'cuda:4', torch.bfloat16, 0, (5376,))
arg18_1 = generate_example_value((1,), (1,), 'cuda:4', torch.bfloat16, 0, (1,))
arg19_1 = generate_example_value((5376,), (1,), 'cuda:4', torch.bfloat16, 0, (5376,))
buf15 = generate_example_value((2496, 5376), (5376, 1), 'cuda:4', torch.float32, 0, (2496, 5376))
buf17 = generate_example_value((2496, 5376), (5376, 1), 'cuda:4', torch.bfloat16, 0, (2496, 5376))
with torch.cuda._DeviceGuard(4):
    triton_red_fused_add_mul_rms_norm_2.run(buf13, arg17_1, buf3, buf4, arg6_1, arg7_1, arg18_1, arg19_1, buf15, buf17, 2496, 5376, stream=raw_stream4)
del buf3, arg6_1, arg7_1, buf4, buf13, arg17_1, arg18_1, arg19_1, buf15, buf17

"""
# AOT ID: ['20_inference']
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


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/3b9947664a7f11210eb529e4e3a82c3c6357ebddbf5fcafa040ea2a5e1f84886/inductor_cache/gd/cgdagsp4auonxhlgw2fgbnr2tcppkbav3wmmjslfkob5mwrxj4kb.py
# Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_1, marlin_gemm_1], Original ATen: [vllm_ir.rms_norm, aten.add, _C.marlin_gemm]
# Source node to ATen node mapping:
#   add => add_18
#   marlin_gemm_1 => marlin_gemm_1
#   rms_norm_default => add_tensor_3, convert_element_type_default_6, convert_element_type_default_7, mean_dim_3, mul_tensor_6, mul_tensor_7, pow_tensor_scalar_3, rsqrt_default_3
#   rms_norm_default_1 => add_tensor_2, convert_element_type_default_4, convert_element_type_default_5, mean_dim_2, mul_tensor_4, mul_tensor_5, pow_tensor_scalar_2, rsqrt_default_2
# Graph fragment:
#   %all_reduce : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=all_reduce]
#   %buf4 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf4]
#   %arg6_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=arg7_1]
#   %buf5 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf5]
#   %arg8_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg8_1]
#   %convert_element_type_default_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%all_reduce, torch.float32), kwargs = {})
#   %pow_tensor_scalar_3 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_6, 2), kwargs = {})
#   %mean_dim_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_3, [-1], True), kwargs = {})
#   %add_tensor_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_3, 1e-06), kwargs = {})
#   %rsqrt_default_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_3,), kwargs = {})
#   %mul_tensor_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_6, %rsqrt_default_3), kwargs = {})
#   %convert_element_type_default_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_6, torch.bfloat16), kwargs = {})
#   %mul_tensor_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_7, %arg6_1), kwargs = {})
#   %add_18 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_7, %arg7_1), kwargs = {})
#   %convert_element_type_default_4 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_18, torch.float32), kwargs = {})
#   %pow_tensor_scalar_2 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_4, 2), kwargs = {})
#   %mean_dim_2 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_2, [-1], True), kwargs = {})
#   %add_tensor_2 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_2, 1e-06), kwargs = {})
#   %rsqrt_default_2 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_2,), kwargs = {})
#   %mul_tensor_4 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_4, %rsqrt_default_2), kwargs = {})
#   %convert_element_type_default_5 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_4, torch.bfloat16), kwargs = {})
#   %mul_tensor_5 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_5, %arg8_1), kwargs = {})
#   %marlin_gemm_1 : Tensor "bf16[s26, 21504][21504, 1]cuda:4"[num_users=2] = call_function[target=torch.ops._C.marlin_gemm.default](args = (%mul_tensor_5, None, %arg9_1, None, %arg10_1, None, None, %arg11_1, %arg12_1, 1125899907892224, %arg1_1, 21504, 5376, False, True, False), kwargs = {})
#   return %buf4,%buf5,%buf6
triton_red_fused_add_marlin_gemm_rms_norm_0 = async_compile.triton('triton_red_fused_add_marlin_gemm_rms_norm_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'out_ptr0': '*fp32', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=4, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_marlin_gemm_rms_norm_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': set(), 'tiling_scores': {'x': 19968, 'r0_': 107369472}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.080542464, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_marlin_gemm_rms_norm_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5376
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
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp4, xmask)
    _tmp22 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp17 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5376.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp14 = tmp13.to(tl.float32)
        tmp16 = tmp14 * tmp15
        tmp18 = tmp16 + tmp17
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp19 * tmp19
        tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
        tmp23 = _tmp22 + tmp21
        _tmp22 = tl.where(r0_mask & xmask, tmp23, _tmp22)
    tmp22 = tl.sum(_tmp22, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp24 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp33 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp35 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp43 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp25 = tmp24.to(tl.float32)
        tmp26 = tl.full([1, 1], 5376.0, tl.float32)
        tmp27 = (tmp4 / tmp26)
        tmp28 = tl.full([1, 1], 1e-06, tl.float32)
        tmp29 = tmp27 + tmp28
        tmp30 = libdevice.rsqrt(tmp29)
        tmp31 = tmp25 * tmp30
        tmp32 = tmp31.to(tl.float32)
        tmp34 = tmp32 * tmp33
        tmp36 = tmp34 + tmp35
        tmp37 = tmp36.to(tl.float32)
        tmp38 = (tmp22 / tmp26)
        tmp39 = tmp38 + tmp28
        tmp40 = libdevice.rsqrt(tmp39)
        tmp41 = tmp37 * tmp40
        tmp42 = tmp41.to(tl.float32)
        tmp44 = tmp42 * tmp43
        tl.store(out_ptr2 + (r0_1 + 5376*x0), tmp44, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/3b9947664a7f11210eb529e4e3a82c3c6357ebddbf5fcafa040ea2a5e1f84886/inductor_cache/yo/cyoc235qzslpztbkgvoexeprkpaqyx3gziyixfkosxhwuxr34mqs.py
# Topologically Sorted Source Nodes: [getitem, gelu, getitem_1, mul, marlin_gemm_2], Original ATen: [aten.slice, aten.gelu, aten.mul, _C.marlin_gemm]
# Source node to ATen node mapping:
#   gelu => add_37, add_38, convert_element_type, convert_element_type_1, mul_36, mul_37, mul_38, mul_39, mul_40, mul_41, tanh
#   getitem => slice_1
#   getitem_1 => slice_2
#   marlin_gemm_2 => marlin_gemm_2
#   mul => mul_46
# Graph fragment:
#   %marlin_gemm_1 : Tensor "bf16[s26, 21504][21504, 1]cuda:4" = PlaceHolder[target=marlin_gemm_1]
#   %slice_1 : Tensor "bf16[s26, 10752][21504, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%marlin_gemm_1, 1, 0, 10752), kwargs = {})
#   %convert_element_type : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%slice_1, torch.float32), kwargs = {})
#   %mul_40 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, 0.5), kwargs = {})
#   %mul_36 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type, %convert_element_type), kwargs = {})
#   %mul_37 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %convert_element_type), kwargs = {})
#   %mul_38 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_37, 0.044715), kwargs = {})
#   %add_37 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, %mul_38), kwargs = {})
#   %mul_39 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_37, 0.7978845608028654), kwargs = {})
#   %tanh : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.tanh.default](args = (%mul_39,), kwargs = {})
#   %add_38 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tanh, 1), kwargs = {})
#   %mul_41 : Tensor "f32[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %add_38), kwargs = {})
#   %convert_element_type_1 : Tensor "bf16[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_41, torch.bfloat16), kwargs = {})
#   %slice_2 : Tensor "bf16[s26, 10752][21504, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%marlin_gemm_1, 1, 10752, 9223372036854775807), kwargs = {})
#   %mul_46 : Tensor "bf16[s26, 10752][10752, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_1, %slice_2), kwargs = {})
#   %marlin_gemm_2 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops._C.marlin_gemm.default](args = (%mul_46, None, %arg13_1, None, %arg14_1, None, None, %arg15_1, %arg16_1, 1125899907892224, %arg1_1, 5376, 10752, False, True, False), kwargs = {})
#   return %buf9
triton_poi_fused_gelu_marlin_gemm_mul_slice_1 = async_compile.triton('triton_poi_fused_gelu_marlin_gemm_mul_slice_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 33554432}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=4, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_gelu_marlin_gemm_mul_slice_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': set(), 'tiling_scores': {'x': 214695936}, 'kernel_num_gb': 0.161021952, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_gelu_marlin_gemm_mul_slice_1(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 10752)
    x1 = xindex // 10752
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 21504*x1), xmask).to(tl.float32)
    tmp16 = tl.load(in_ptr0 + (10752 + x0 + 21504*x1), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.full([1], 0.5, tl.float32)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp1 * tmp1
    tmp5 = tmp4 * tmp1
    tmp6 = tl.full([1], 0.044715, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp1 + tmp7
    tmp9 = tl.full([1], 0.7978845608028654, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = libdevice.tanh(tmp10)
    tmp12 = tl.full([1], 1.0, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = tmp3 * tmp13
    tmp15 = tmp14.to(tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/3b9947664a7f11210eb529e4e3a82c3c6357ebddbf5fcafa040ea2a5e1f84886/inductor_cache/pv/cpvt7kqs7mdeftsmdoebn53d54rf45ioxs7stax5x6ljlsavwdel.py
# Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_2, add_1, mul_1, rms_norm_default_3], Original ATen: [vllm_ir.rms_norm, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add => add_18
#   add_1 => add_63
#   mul_1 => mul_67
#   rms_norm_default => add_tensor_3, convert_element_type_default_6, convert_element_type_default_7, mean_dim_3, mul_tensor_6, mul_tensor_7, pow_tensor_scalar_3, rsqrt_default_3
#   rms_norm_default_2 => add_tensor_1, convert_element_type_default_2, convert_element_type_default_3, mean_dim_1, mul_tensor_2, mul_tensor_3, pow_tensor_scalar_1, rsqrt_default_1
#   rms_norm_default_3 => add_tensor, convert_element_type_default, convert_element_type_default_1, mean_dim, mul_tensor, mul_tensor_1, pow_tensor_scalar, rsqrt_default
# Graph fragment:
#   %all_reduce_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=all_reduce_1]
#   %buf14 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf14]
#   %arg17_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg17_1]
#   %all_reduce : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=all_reduce]
#   %buf4 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf4]
#   %arg6_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=arg7_1]
#   %arg18_1 : Tensor "bf16[1][1]cuda:4" = PlaceHolder[target=arg18_1]
#   %convert_element_type_default : Tensor "f32[s26, 5376][5376, 1]cuda:4" = PlaceHolder[target=convert_element_type_default]
#   %buf16 : Tensor "f32[s26, 1][1, s26]cuda:4" = PlaceHolder[target=buf16]
#   %arg19_1 : Tensor "bf16[5376][1]cuda:4" = PlaceHolder[target=arg19_1]
#   %convert_element_type_default_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%all_reduce, torch.float32), kwargs = {})
#   %pow_tensor_scalar_3 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_6, 2), kwargs = {})
#   %mean_dim_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_3, [-1], True), kwargs = {})
#   %add_tensor_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_3, 1e-06), kwargs = {})
#   %rsqrt_default_3 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_3,), kwargs = {})
#   %mul_tensor_6 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_6, %rsqrt_default_3), kwargs = {})
#   %convert_element_type_default_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_6, torch.bfloat16), kwargs = {})
#   %mul_tensor_7 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_7, %arg6_1), kwargs = {})
#   %add_18 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_7, %arg7_1), kwargs = {})
#   %convert_element_type_default_2 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%all_reduce_1, torch.float32), kwargs = {})
#   %pow_tensor_scalar_1 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default_2, 2), kwargs = {})
#   %mean_dim_1 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar_1, [-1], True), kwargs = {})
#   %add_tensor_1 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim_1, 1e-06), kwargs = {})
#   %rsqrt_default_1 : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_1,), kwargs = {})
#   %mul_tensor_2 : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_2, %rsqrt_default_1), kwargs = {})
#   %convert_element_type_default_3 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_2, torch.bfloat16), kwargs = {})
#   %mul_tensor_3 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_3, %arg17_1), kwargs = {})
#   %add_63 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_3, %add_18), kwargs = {})
#   %mul_67 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_63, %arg18_1), kwargs = {})
#   %convert_element_type_default : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_67, torch.float32), kwargs = {})
#   %pow_tensor_scalar : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_default, 2), kwargs = {})
#   %mean_dim : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar, [-1], True), kwargs = {})
#   %add_tensor : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim, 1e-06), kwargs = {})
#   %rsqrt_default : Tensor "f32[s26, 1][1, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor,), kwargs = {})
#   %mul_tensor : Tensor "f32[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default, %rsqrt_default), kwargs = {})
#   %convert_element_type_default_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor, torch.bfloat16), kwargs = {})
#   %mul_tensor_1 : Tensor "bf16[s26, 5376][5376, 1]cuda:4"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_1, %arg19_1), kwargs = {})
#   return %buf14,%convert_element_type_default,%buf16,%mul_tensor_1
triton_red_fused_add_mul_rms_norm_2 = async_compile.triton('triton_red_fused_add_mul_rms_norm_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'in_ptr6': '*bf16', 'in_ptr7': '*bf16', 'out_ptr1': '*fp32', 'out_ptr3': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=4, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_mul_rms_norm_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': set(), 'tiling_scores': {'x': 9984, 'r0_': 134217216}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.161064194, 'kernel_flop': 0, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_mul_rms_norm_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr1, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5376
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
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tmp19 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr6 + (0)).to(tl.float32)
    tmp31 = tl.broadcast_to(tmp30, [1, 1])
    _tmp36 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp17 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp25 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp27 = tl.load(in_ptr5 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5376.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp14 = tmp13.to(tl.float32)
        tmp16 = tmp14 * tmp15
        tmp18 = tmp17.to(tl.float32)
        tmp20 = (tmp19 / tmp8)
        tmp21 = tmp20 + tmp10
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp18 * tmp22
        tmp24 = tmp23.to(tl.float32)
        tmp26 = tmp24 * tmp25
        tmp28 = tmp26 + tmp27
        tmp29 = tmp16 + tmp28
        tmp32 = tmp29 * tmp31
        tmp33 = tmp32.to(tl.float32)
        tmp34 = tmp33 * tmp33
        tmp35 = tl.broadcast_to(tmp34, [XBLOCK, R0_BLOCK])
        tmp37 = _tmp36 + tmp35
        _tmp36 = tl.where(r0_mask & xmask, tmp37, _tmp36)
        tl.store(out_ptr1 + (r0_1 + 5376*x0), tmp33, r0_mask & xmask)
    tmp36 = tl.sum(_tmp36, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp38 = tl.load(out_ptr1 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp46 = tl.load(in_ptr7 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp39 = tl.full([1, 1], 5376.0, tl.float32)
        tmp40 = (tmp36 / tmp39)
        tmp41 = tl.full([1, 1], 1e-06, tl.float32)
        tmp42 = tmp40 + tmp41
        tmp43 = libdevice.rsqrt(tmp42)
        tmp44 = tmp38 * tmp43
        tmp45 = tmp44.to(tl.float32)
        tmp47 = tmp45 * tmp46
        tl.store(out_ptr3 + (r0_1 + 5376*x0), tmp47, r0_mask & xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1 = args
        args.clear()
        s26 = arg1_1
        s80 = s26
        assert_size_stride(arg0_1, (s26, 16, 512), (8192, 512, 1), 'input')
        assert_size_stride(arg2_1, (512, 10752), (10752, 1), 'input')
        assert_size_stride(arg3_1, (256, 5376), (5376, 1), 'input')
        assert_size_stride(arg5_1, (170, ), (1, ), 'input')
        with torch.cuda._DeviceGuard(4):
            torch.cuda.set_device(4)
            arg0_1 = copy_if_misaligned(arg0_1)
            arg2_1 = copy_if_misaligned(arg2_1)
            arg3_1 = copy_if_misaligned(arg3_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            # Topologically Sorted Source Nodes: [view, marlin_gemm], Original ATen: [aten.view, _C.marlin_gemm]
            buf0 = torch.ops._C.marlin_gemm.default(reinterpret_tensor(arg0_1, (s26, 8192), (8192, 1), 0), None, arg2_1, None, arg3_1, None, None, arg4_1, arg5_1, 1125899907892224, s26, 5376, 8192, False, True, False)
            del arg0_1
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            buf1 = buf0
            assert_size_stride(buf1, (s26, 5376), (5376, 1), 'torch.ops._C.marlin_gemm.default')
            assert_alignment(buf1, 16, 'torch.ops._C.marlin_gemm.default')
            del buf0
            # Topologically Sorted Source Nodes: [all_reduce], Original ATen: [vllm.all_reduce]
            buf2 = torch.ops.vllm.all_reduce.default(buf1, 'tp:0')
            buf3 = buf2
            assert_size_stride(buf3, (s26, 5376), (5376, 1), 'torch.ops.vllm.all_reduce.default')
            assert_alignment(buf3, 16, 'torch.ops.vllm.all_reduce.default')
            del buf2
            assert_size_stride(arg6_1, (5376, ), (1, ), 'input')
            assert_size_stride(arg7_1, (s26, 5376), (5376, 1), 'input')
            assert_size_stride(arg8_1, (5376, ), (1, ), 'input')
            arg6_1 = copy_if_misaligned(arg6_1)
            arg7_1 = copy_if_misaligned(arg7_1)
            arg8_1 = copy_if_misaligned(arg8_1)
            buf4 = empty_strided_cuda((s26, 1), (1, s26), torch.float32)
            buf6 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_1, marlin_gemm_1], Original ATen: [vllm_ir.rms_norm, aten.add, _C.marlin_gemm]
            raw_stream4 = get_raw_stream(4)
            triton_red_fused_add_marlin_gemm_rms_norm_0.run(buf3, arg6_1, arg7_1, arg8_1, buf4, buf6, s26, 5376, stream=raw_stream4)
            del arg8_1
            assert_size_stride(arg9_1, (336, 43008), (43008, 1), 'input')
            assert_size_stride(arg10_1, (168, 21504), (21504, 1), 'input')
            assert_size_stride(arg12_1, (170, ), (1, ), 'input')
            arg9_1 = copy_if_misaligned(arg9_1)
            arg10_1 = copy_if_misaligned(arg10_1)
            arg11_1 = copy_if_misaligned(arg11_1)
            arg12_1 = copy_if_misaligned(arg12_1)
            # Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_1, marlin_gemm_1], Original ATen: [vllm_ir.rms_norm, aten.add, _C.marlin_gemm]
            buf7 = torch.ops._C.marlin_gemm.default(buf6, None, arg9_1, None, arg10_1, None, None, arg11_1, arg12_1, 1125899907892224, s26, 21504, 5376, False, True, False)
            del arg10_1
            del arg11_1
            del arg12_1
            del arg9_1
            del buf6
            buf8 = buf7
            assert_size_stride(buf8, (s26, 21504), (21504, 1), 'torch.ops._C.marlin_gemm.default')
            assert_alignment(buf8, 16, 'torch.ops._C.marlin_gemm.default')
            del buf7
            buf9 = empty_strided_cuda((s26, 10752), (10752, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [getitem, gelu, getitem_1, mul, marlin_gemm_2], Original ATen: [aten.slice, aten.gelu, aten.mul, _C.marlin_gemm]
            triton_poi_fused_gelu_marlin_gemm_mul_slice_1_xnumel = 10752*s26
            raw_stream4 = get_raw_stream(4)
            triton_poi_fused_gelu_marlin_gemm_mul_slice_1.run(buf8, buf9, triton_poi_fused_gelu_marlin_gemm_mul_slice_1_xnumel, stream=raw_stream4)
            del buf8
            assert_size_stride(arg13_1, (672, 10752), (10752, 1), 'input')
            assert_size_stride(arg14_1, (336, 5376), (5376, 1), 'input')
            assert_size_stride(arg16_1, (170, ), (1, ), 'input')
            arg13_1 = copy_if_misaligned(arg13_1)
            arg14_1 = copy_if_misaligned(arg14_1)
            arg15_1 = copy_if_misaligned(arg15_1)
            arg16_1 = copy_if_misaligned(arg16_1)
            # Topologically Sorted Source Nodes: [getitem, gelu, getitem_1, mul, marlin_gemm_2], Original ATen: [aten.slice, aten.gelu, aten.mul, _C.marlin_gemm]
            buf10 = torch.ops._C.marlin_gemm.default(buf9, None, arg13_1, None, arg14_1, None, None, arg15_1, arg16_1, 1125899907892224, s26, 5376, 10752, False, True, False)
            del arg13_1
            del arg14_1
            del arg15_1
            del arg16_1
            del buf9
            buf11 = buf10
            assert_size_stride(buf11, (s26, 5376), (5376, 1), 'torch.ops._C.marlin_gemm.default')
            assert_alignment(buf11, 16, 'torch.ops._C.marlin_gemm.default')
            del buf10
            # Topologically Sorted Source Nodes: [all_reduce_1], Original ATen: [vllm.all_reduce]
            buf12 = torch.ops.vllm.all_reduce.default(buf11, 'tp:0')
            buf13 = buf12
            assert_size_stride(buf13, (s26, 5376), (5376, 1), 'torch.ops.vllm.all_reduce.default')
            assert_alignment(buf13, 16, 'torch.ops.vllm.all_reduce.default')
            del buf12
            assert_size_stride(arg17_1, (5376, ), (1, ), 'input')
            assert_size_stride(arg18_1, (1, ), (1, ), 'input')
            assert_size_stride(arg19_1, (5376, ), (1, ), 'input')
            arg17_1 = copy_if_misaligned(arg17_1)
            arg18_1 = copy_if_misaligned(arg18_1)
            arg19_1 = copy_if_misaligned(arg19_1)
            buf15 = empty_strided_cuda((s26, 5376), (5376, 1), torch.float32)
            buf17 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [rms_norm_default, add, rms_norm_default_2, add_1, mul_1, rms_norm_default_3], Original ATen: [vllm_ir.rms_norm, aten.add, aten.mul]
            raw_stream4 = get_raw_stream(4)
            triton_red_fused_add_mul_rms_norm_2.run(buf13, arg17_1, buf3, buf4, arg6_1, arg7_1, arg18_1, arg19_1, buf15, buf17, s26, 5376, stream=raw_stream4)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg6_1
            del arg7_1
            del buf13
            del buf15
            del buf3
            del buf4
        return (buf17, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2496, 16, 512), (8192, 512, 1), device='cuda:4', dtype=torch.bfloat16)
    arg1_1 = 2496
    arg2_1 = rand_strided((512, 10752), (10752, 1), device='cuda:4', dtype=torch.int32)
    arg3_1 = rand_strided((256, 5376), (5376, 1), device='cuda:4', dtype=torch.bfloat16)
    arg4_1 = rand_strided((0, ), (1, ), device='cuda:4', dtype=torch.int32)
    arg5_1 = rand_strided((170, ), (1, ), device='cuda:4', dtype=torch.int32)
    arg6_1 = rand_strided((5376, ), (1, ), device='cuda:4', dtype=torch.bfloat16)
    arg7_1 = rand_strided((2496, 5376), (5376, 1), device='cuda:4', dtype=torch.bfloat16)
    arg8_1 = rand_strided((5376, ), (1, ), device='cuda:4', dtype=torch.bfloat16)
    arg9_1 = rand_strided((336, 43008), (43008, 1), device='cuda:4', dtype=torch.int32)
    arg10_1 = rand_strided((168, 21504), (21504, 1), device='cuda:4', dtype=torch.bfloat16)
    arg11_1 = rand_strided((0, ), (1, ), device='cuda:4', dtype=torch.int32)
    arg12_1 = rand_strided((170, ), (1, ), device='cuda:4', dtype=torch.int32)
    arg13_1 = rand_strided((672, 10752), (10752, 1), device='cuda:4', dtype=torch.int32)
    arg14_1 = rand_strided((336, 5376), (5376, 1), device='cuda:4', dtype=torch.bfloat16)
    arg15_1 = rand_strided((0, ), (1, ), device='cuda:4', dtype=torch.int32)
    arg16_1 = rand_strided((170, ), (1, ), device='cuda:4', dtype=torch.int32)
    arg17_1 = rand_strided((5376, ), (1, ), device='cuda:4', dtype=torch.bfloat16)
    arg18_1 = rand_strided((1, ), (1, ), device='cuda:4', dtype=torch.bfloat16)
    arg19_1 = rand_strided((5376, ), (1, ), device='cuda:4', dtype=torch.bfloat16)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
