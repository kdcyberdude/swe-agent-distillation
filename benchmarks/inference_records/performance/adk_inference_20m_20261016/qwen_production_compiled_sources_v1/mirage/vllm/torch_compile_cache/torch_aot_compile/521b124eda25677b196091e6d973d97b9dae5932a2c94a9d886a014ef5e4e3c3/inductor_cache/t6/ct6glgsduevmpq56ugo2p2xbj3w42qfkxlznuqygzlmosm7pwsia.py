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


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/521b124eda25677b196091e6d973d97b9dae5932a2c94a9d886a014ef5e4e3c3/inductor_cache/yu/cyu6lrn3gahtcln3umy4em5wqerajnol537hkljztdp72he4vks2.py
# Topologically Sorted Source Nodes: [float_1, add, fused_add_rms_norm_default, per_token_group_fp8_quant_1], Original ATen: [aten._to_copy, aten.add, vllm_ir.fused_add_rms_norm, _C.per_token_group_fp8_quant]
# Source node to ATen node mapping:
#   add => add_18
#   float_1 => convert_element_type
#   fused_add_rms_norm_default => add_tensor, add_tensor_1, convert_element_type_default, convert_element_type_default_1, convert_element_type_default_2, convert_element_type_default_3, mean_dim, mul_tensor, mul_tensor_1, pow_tensor_scalar, rsqrt_default
#   per_token_group_fp8_quant_1 => per_token_group_fp8_quant_default
# Graph fragment:
#   %w8a8_triton_block_scaled_mm_func : Tensor "bf16[s18, 5120][5120, 1]cuda:0" = PlaceHolder[target=w8a8_triton_block_scaled_mm_func]
#   %arg6_1 : Tensor "bf16[s18, 5120][5120, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %buf8 : Tensor "f32[s18, 1][1, s18]cuda:0" = PlaceHolder[target=buf8]
#   %arg5_1 : Tensor "bf16[5120][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %convert_element_type : Tensor "f32[5120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg5_1, torch.float32), kwargs = {})
#   %add_18 : Tensor "f32[5120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, 1.0), kwargs = {})
#   %convert_element_type_default : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%w8a8_triton_block_scaled_mm_func, torch.float32), kwargs = {})
#   %convert_element_type_default_1 : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg6_1, torch.float32), kwargs = {})
#   %add_tensor : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_default, %convert_element_type_default_1), kwargs = {})
#   %convert_element_type_default_2 : Tensor "bf16[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_tensor, torch.bfloat16), kwargs = {})
#   %pow_tensor_scalar : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_tensor, 2), kwargs = {})
#   %mean_dim : Tensor "f32[s18, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar, [-1], True), kwargs = {})
#   %add_tensor_1 : Tensor "f32[s18, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim, 1e-06), kwargs = {})
#   %rsqrt_default : Tensor "f32[s18, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_1,), kwargs = {})
#   %mul_tensor : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_tensor, %rsqrt_default), kwargs = {})
#   %mul_tensor_1 : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_tensor, %add_18), kwargs = {})
#   %convert_element_type_default_3 : Tensor "bf16[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_1, torch.bfloat16), kwargs = {})
#   %per_token_group_fp8_quant_default : [num_users=0] = call_function[target=torch.ops._C.per_token_group_fp8_quant.default](args = (%convert_element_type_default_3, %empty_2, %empty_3, 128, 1e-10, -448.0, 448.0, False, False, False), kwargs = {})
#   return %buf8,%convert_element_type_default_2,%buf11
triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0 = async_compile.triton('triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr1': '*bf16', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=128, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': set(), 'tiling_scores': {'x': 0, 'r0_': 125839360}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.08389632, 'kernel_flop': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5120
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp2 = tl.load(in_ptr1 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tmp2.to(tl.float32)
        tmp4 = tmp1 + tmp3
        tmp5 = tmp4 * tmp4
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
        tmp9 = tmp4.to(tl.float32)
        tl.store(out_ptr1 + (r0_1 + 5120*x0), tmp9, r0_mask & xmask)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp10 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp12 = tl.load(in_ptr1 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp21 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp11 = tmp10.to(tl.float32)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp11 + tmp13
        tmp15 = tl.full([1, 1], 5120.0, tl.float32)
        tmp16 = (tmp7 / tmp15)
        tmp17 = tl.full([1, 1], 1e-06, tl.float32)
        tmp18 = tmp16 + tmp17
        tmp19 = libdevice.rsqrt(tmp18)
        tmp20 = tmp14 * tmp19
        tmp22 = tmp21.to(tl.float32)
        tmp23 = tl.full([1, 1], 1.0, tl.float32)
        tmp24 = tmp22 + tmp23
        tmp25 = tmp20 * tmp24
        tmp26 = tmp25.to(tl.float32)
        tl.store(out_ptr2 + (r0_1 + 5120*x0), tmp26, r0_mask & xmask)
''', device_str='cuda')

async_compile.wait(globals())
del async_compile

import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
with torch.cuda._DeviceGuard(0):
    raw_stream0 = get_raw_stream(0)
raw_stream0 = get_raw_stream(0)
buf6 = generate_example_value((2048, 5120), (5120, 1), 'cuda:0', torch.bfloat16, 0, (2048, 5120))
arg6_1 = generate_example_value((2048, 5120), (5120, 1), 'cuda:0', torch.bfloat16, 0, (2048, 5120))
arg5_1 = generate_example_value((5120,), (1,), 'cuda:0', torch.bfloat16, 0, (5120,))
buf7 = generate_example_value((2048, 5120), (5120, 1), 'cuda:0', torch.bfloat16, 0, (2048, 5120))
buf11 = generate_example_value((2048, 5120), (5120, 1), 'cuda:0', torch.bfloat16, 0, (2048, 5120))
with torch.cuda._DeviceGuard(0):
    triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0.run(buf6, arg6_1, arg5_1, buf7, buf11, 2048, 5120, stream=raw_stream0)
del buf6, arg6_1, arg5_1, buf7, buf11

"""
# AOT ID: ['10_inference']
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


# kernel path: /kaggle/working/cache/vllm/torch_compile_cache/torch_aot_compile/521b124eda25677b196091e6d973d97b9dae5932a2c94a9d886a014ef5e4e3c3/inductor_cache/yu/cyu6lrn3gahtcln3umy4em5wqerajnol537hkljztdp72he4vks2.py
# Topologically Sorted Source Nodes: [float_1, add, fused_add_rms_norm_default, per_token_group_fp8_quant_1], Original ATen: [aten._to_copy, aten.add, vllm_ir.fused_add_rms_norm, _C.per_token_group_fp8_quant]
# Source node to ATen node mapping:
#   add => add_18
#   float_1 => convert_element_type
#   fused_add_rms_norm_default => add_tensor, add_tensor_1, convert_element_type_default, convert_element_type_default_1, convert_element_type_default_2, convert_element_type_default_3, mean_dim, mul_tensor, mul_tensor_1, pow_tensor_scalar, rsqrt_default
#   per_token_group_fp8_quant_1 => per_token_group_fp8_quant_default
# Graph fragment:
#   %w8a8_triton_block_scaled_mm_func : Tensor "bf16[s18, 5120][5120, 1]cuda:0" = PlaceHolder[target=w8a8_triton_block_scaled_mm_func]
#   %arg6_1 : Tensor "bf16[s18, 5120][5120, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %buf8 : Tensor "f32[s18, 1][1, s18]cuda:0" = PlaceHolder[target=buf8]
#   %arg5_1 : Tensor "bf16[5120][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %convert_element_type : Tensor "f32[5120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg5_1, torch.float32), kwargs = {})
#   %add_18 : Tensor "f32[5120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, 1.0), kwargs = {})
#   %convert_element_type_default : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%w8a8_triton_block_scaled_mm_func, torch.float32), kwargs = {})
#   %convert_element_type_default_1 : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg6_1, torch.float32), kwargs = {})
#   %add_tensor : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_default, %convert_element_type_default_1), kwargs = {})
#   %convert_element_type_default_2 : Tensor "bf16[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_tensor, torch.bfloat16), kwargs = {})
#   %pow_tensor_scalar : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_tensor, 2), kwargs = {})
#   %mean_dim : Tensor "f32[s18, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_tensor_scalar, [-1], True), kwargs = {})
#   %add_tensor_1 : Tensor "f32[s18, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_dim, 1e-06), kwargs = {})
#   %rsqrt_default : Tensor "f32[s18, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_tensor_1,), kwargs = {})
#   %mul_tensor : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_tensor, %rsqrt_default), kwargs = {})
#   %mul_tensor_1 : Tensor "f32[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_tensor, %add_18), kwargs = {})
#   %convert_element_type_default_3 : Tensor "bf16[s18, 5120][5120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_tensor_1, torch.bfloat16), kwargs = {})
#   %per_token_group_fp8_quant_default : [num_users=0] = call_function[target=torch.ops._C.per_token_group_fp8_quant.default](args = (%convert_element_type_default_3, %empty_2, %empty_3, 128, 1e-10, -448.0, 448.0, False, False, False), kwargs = {})
#   return %buf8,%convert_element_type_default_2,%buf11
triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0 = async_compile.triton('triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr1': '*bf16', 'out_ptr2': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=128, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': set(), 'tiling_scores': {'x': 0, 'r0_': 125839360}, 'add_persistent_rblock': True, 'kernel_num_gb': 0.08389632, 'kernel_flop': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    r0_numel = 5120
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp2 = tl.load(in_ptr1 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tmp2.to(tl.float32)
        tmp4 = tmp1 + tmp3
        tmp5 = tmp4 * tmp4
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
        tmp9 = tmp4.to(tl.float32)
        tl.store(out_ptr1 + (r0_1 + 5120*x0), tmp9, r0_mask & xmask)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp10 = tl.load(in_ptr0 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp12 = tl.load(in_ptr1 + (r0_1 + 5120*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp21 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp11 = tmp10.to(tl.float32)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp11 + tmp13
        tmp15 = tl.full([1, 1], 5120.0, tl.float32)
        tmp16 = (tmp7 / tmp15)
        tmp17 = tl.full([1, 1], 1e-06, tl.float32)
        tmp18 = tmp16 + tmp17
        tmp19 = libdevice.rsqrt(tmp18)
        tmp20 = tmp14 * tmp19
        tmp22 = tmp21.to(tl.float32)
        tmp23 = tl.full([1, 1], 1.0, tl.float32)
        tmp24 = tmp22 + tmp23
        tmp25 = tmp20 * tmp24
        tmp26 = tmp25.to(tl.float32)
        tl.store(out_ptr2 + (r0_1 + 5120*x0), tmp26, r0_mask & xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1 = args
        args.clear()
        s72 = arg1_1
        s18 = arg2_1
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((s18, 6144), (6144, 1), torch.float8_e4m3fn)
            buf1 = empty_strided_cuda((s18, 48), (48, 1), torch.float32)
            assert_size_stride(arg0_1, (s18, 48, 128), (6144, 128, 1), 'input')
            arg0_1 = copy_if_misaligned(arg0_1)
            # Topologically Sorted Source Nodes: [flatten, per_token_group_fp8_quant], Original ATen: [aten.view, _C.per_token_group_fp8_quant]
            torch.ops._C.per_token_group_fp8_quant.default(reinterpret_tensor(arg0_1, (s18, 6144), (6144, 1), 0), buf0, buf1, 128, 1e-10, -448.0, 448.0, False, False, False)
            del arg0_1
            assert_size_stride(arg3_1, (5120, 6144), (6144, 1), 'input')
            assert_size_stride(arg4_1, (40, 48), (48, 1), 'input')
            arg3_1 = copy_if_misaligned(arg3_1)
            arg4_1 = copy_if_misaligned(arg4_1)
            # Topologically Sorted Source Nodes: [w8a8_triton_block_scaled_mm_func], Original ATen: [vllm.w8a8_triton_block_scaled_mm_func]
            buf5 = torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default(buf0, arg3_1, buf1, arg4_1, [128, 128], torch.bfloat16)
            del arg3_1
            del arg4_1
            del buf0
            del buf1
            buf6 = buf5
            assert_size_stride(buf6, (s18, 5120), (5120, 1), 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            assert_alignment(buf6, 16, 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            del buf5
            assert_size_stride(arg6_1, (s18, 5120), (5120, 1), 'input')
            assert_size_stride(arg5_1, (5120, ), (1, ), 'input')
            arg6_1 = copy_if_misaligned(arg6_1)
            arg5_1 = copy_if_misaligned(arg5_1)
            buf7 = empty_strided_cuda((s18, 5120), (5120, 1), torch.bfloat16)
            buf11 = empty_strided_cuda((s18, 5120), (5120, 1), torch.bfloat16)
            # Topologically Sorted Source Nodes: [float_1, add, fused_add_rms_norm_default, per_token_group_fp8_quant_1], Original ATen: [aten._to_copy, aten.add, vllm_ir.fused_add_rms_norm, _C.per_token_group_fp8_quant]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__to_copy_add_fused_add_rms_norm_per_token_group_fp8_quant_0.run(buf6, arg6_1, arg5_1, buf7, buf11, s18, 5120, stream=raw_stream0)
            del arg5_1
            del arg6_1
            del buf6
            buf9 = empty_strided_cuda((s18, 5120), (5120, 1), torch.float8_e4m3fn)
            buf10 = empty_strided_cuda((s18, 40), (40, 1), torch.float32)
            # Topologically Sorted Source Nodes: [float_1, add, fused_add_rms_norm_default, per_token_group_fp8_quant_1], Original ATen: [aten._to_copy, aten.add, vllm_ir.fused_add_rms_norm, _C.per_token_group_fp8_quant]
            torch.ops._C.per_token_group_fp8_quant.default(buf11, buf9, buf10, 128, 1e-10, -448.0, 448.0, False, False, False)
            del buf11
            assert_size_stride(arg7_1, (34816, 5120), (5120, 1), 'input')
            assert_size_stride(arg8_1, (272, 40), (40, 1), 'input')
            arg7_1 = copy_if_misaligned(arg7_1)
            arg8_1 = copy_if_misaligned(arg8_1)
            # Topologically Sorted Source Nodes: [w8a8_triton_block_scaled_mm_func_1], Original ATen: [vllm.w8a8_triton_block_scaled_mm_func]
            buf15 = torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default(buf9, arg7_1, buf10, arg8_1, [128, 128], torch.bfloat16)
            del arg7_1
            del arg8_1
            del buf10
            del buf9
            buf16 = buf15
            assert_size_stride(buf16, (s18, 34816), (34816, 1), 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            assert_alignment(buf16, 16, 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            del buf15
            buf17 = empty_strided_cuda((s18, 17408), (17408, 1), torch.float8_e4m3fn)
            buf18 = empty_strided_cuda((s18, 136), (136, 1), torch.float32)
            # Topologically Sorted Source Nodes: [], Original ATen: []
            torch.ops._C.silu_and_mul_per_block_quant.default(buf17, buf16, buf18, 128, scale_ub=None, is_scale_transposed=False)
            del buf16
            assert_size_stride(arg9_1, (5120, 17408), (17408, 1), 'input')
            assert_size_stride(arg10_1, (40, 136), (136, 1), 'input')
            arg9_1 = copy_if_misaligned(arg9_1)
            arg10_1 = copy_if_misaligned(arg10_1)
            # Topologically Sorted Source Nodes: [w8a8_triton_block_scaled_mm_func_2], Original ATen: [vllm.w8a8_triton_block_scaled_mm_func]
            buf22 = torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default(buf17, arg9_1, buf18, arg10_1, [128, 128], torch.bfloat16)
            del arg10_1
            del arg9_1
            del buf17
            del buf18
            buf23 = buf22
            assert_size_stride(buf23, (s18, 5120), (5120, 1), 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            assert_alignment(buf23, 16, 'torch.ops.vllm.w8a8_triton_block_scaled_mm_func.default')
            del buf22
        return (buf23, buf7, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2048, 48, 128), (6144, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg1_1 = 2048
    arg2_1 = 2048
    arg3_1 = rand_strided((5120, 6144), (6144, 1), device='cuda:0', dtype=torch.float8_e4m3fn)
    arg4_1 = rand_strided((40, 48), (48, 1), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((5120, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg6_1 = rand_strided((2048, 5120), (5120, 1), device='cuda:0', dtype=torch.bfloat16)
    arg7_1 = rand_strided((34816, 5120), (5120, 1), device='cuda:0', dtype=torch.float8_e4m3fn)
    arg8_1 = rand_strided((272, 40), (40, 1), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((5120, 17408), (17408, 1), device='cuda:0', dtype=torch.float8_e4m3fn)
    arg10_1 = rand_strided((40, 136), (136, 1), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
