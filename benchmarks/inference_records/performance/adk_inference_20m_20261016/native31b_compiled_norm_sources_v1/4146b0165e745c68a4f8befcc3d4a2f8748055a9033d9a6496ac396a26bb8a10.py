
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch

@triton_heuristics.reduction(
    size_hints={'x': 65536, 'r0_': 512},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*i64', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'out_ptr1': '*bf16', 'out_ptr3': '*bf16', 'out_ptr5': '*bf16', 'xnumel_0': 'i32', 'xnumel_1': 'i32', 'xnumel_2': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=3, multi_processor_count=170, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'SequentialComboKernelGrid', 'combo_grid_meta': {'num_kernels': 3, 'min_blocks': None, 'autotune_grouping': True, 'default_config': None, 'no_x_dim_0': False, 'xnumel_0': None, 'no_x_dim_1': None, 'xnumel_1': None, 'no_x_dim_2': None, 'xnumel_2': None}, 'kernel_name': 'triton_red_fused_3', 'mutated_arg_names': [], 'optimize_mem': True, 'backend_hash': '17BFA8DD7BD831FE3D265196C8C35E9052331D6614CD86DD88A4293D2A846B67', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'max_persistent_rblock': 512}
)
@triton.jit
def triton_red_fused_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr3, out_ptr5, xnumel_0, xnumel_1, xnumel_2, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(xnumel_2, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 512
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_0
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x0 = (xindex % 16)
        x1 = xindex // 16
        _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x3 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            tmp0 = tl.load(in_ptr0 + (r0_2 + 512*x0 + 10240*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
            r0_2 = r0_index
            tmp6 = (r0_2).to(tl.int32)
            tmp7 = tl.full([1, 1], 0, tl.int64)
            tmp8 = tmp6 >= tmp7
            tmp9 = (r0_2).to(tl.int64)
            tmp10 = (tmp9).to(tl.int64)
            tmp11 = tl.full([1, 1], 256, tl.int64)
            tmp12 = tmp10 < tmp11
            tmp13 = tl.load(in_ptr0 + (512*x0 + 10240*x1 + (r0_2)), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp14 = tmp13.to(tl.float32)
            tmp15 = tl.full([1, 1], 512.0, tl.float32)
            tmp16 = (tmp4 / tmp15)
            tmp17 = tl.full([1, 1], 1e-06, tl.float32)
            tmp18 = tmp16 + tmp17
            tmp19 = libdevice.rsqrt(tmp18)
            tmp20 = tmp14 * tmp19
            tmp21 = tmp20.to(tl.float32)
            tmp22 = tl.load(in_ptr1 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp23 = tmp21 * tmp22
            tmp24 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0)
            tmp25 = (tl.full([1, 1], 262144, tl.int32)).to(tl.int32)
            tmp26 = tmp24 + tmp25
            tmp27 = tmp24 < 0
            tmp28 = tl.where(tmp27, tmp26, tmp24)
            tl.device_assert(((0 <= tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK]) < 262144)) | ~(r0_mask & tmp12 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK]) < 262144")
            tmp30 = tl.load(in_ptr3 + (tl.broadcast_to(512*tmp28 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp31 = tmp23 * tmp30
            tmp32 = tl.load(in_ptr0 + (256 + 512*x0 + 10240*x1 + (r0_2)), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp33 = tmp32.to(tl.float32)
            tmp34 = tmp33 * tmp19
            tmp35 = tmp34.to(tl.float32)
            tmp36 = tl.load(in_ptr1 + (tl.broadcast_to(256 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp37 = tmp35 * tmp36
            tmp38 = tl.load(in_ptr3 + (tl.broadcast_to(256 + 512*tmp28 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp39 = tmp37 * tmp38
            tmp40 = tmp31 - tmp39
            tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
            tmp42 = tl.where(tmp12, tmp40, tmp41)
            tmp43 = tmp6 >= tmp11
            tmp44 = tl.full([1, 1], 512, tl.int64)
            tmp45 = tmp6 < tmp44
            tmp46 = tl.load(in_ptr0 + (256 + 512*x0 + 10240*x1 + ((-256) + r0_2)), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp47 = tmp46.to(tl.float32)
            tmp48 = tl.full([1, 1], 512.0, tl.float32)
            tmp49 = (tmp4 / tmp48)
            tmp50 = tl.full([1, 1], 1e-06, tl.float32)
            tmp51 = tmp49 + tmp50
            tmp52 = libdevice.rsqrt(tmp51)
            tmp53 = tmp47 * tmp52
            tmp54 = tmp53.to(tl.float32)
            tmp55 = tl.load(in_ptr1 + (tl.broadcast_to(256 + ((-256) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp56 = tmp54 * tmp55
            tmp57 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0)
            tmp58 = (tl.full([1, 1], 262144, tl.int32)).to(tl.int32)
            tmp59 = tmp57 + tmp58
            tmp60 = tmp57 < 0
            tmp61 = tl.where(tmp60, tmp59, tmp57)
            tl.device_assert(((0 <= tl.broadcast_to(tmp61, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp61, [XBLOCK, R0_BLOCK]) < 262144)) | ~(r0_mask & tmp43 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp61, [XBLOCK, R0_BLOCK]) < 262144")
            tmp63 = tl.load(in_ptr3 + (tl.broadcast_to(512*tmp61 + ((-256) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp64 = tmp56 * tmp63
            tmp65 = tl.load(in_ptr0 + (512*x0 + 10240*x1 + ((-256) + r0_2)), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp66 = tmp65.to(tl.float32)
            tmp67 = tmp66 * tmp52
            tmp68 = tmp67.to(tl.float32)
            tmp69 = tl.load(in_ptr1 + (tl.broadcast_to((-256) + r0_2, [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp70 = tmp68 * tmp69
            tmp71 = tl.load(in_ptr3 + (tl.broadcast_to(256 + 512*tmp61 + ((-256) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp72 = tmp70 * tmp71
            tmp73 = tmp64 + tmp72
            tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
            tmp75 = tl.where(tmp43, tmp73, tmp74)
            tmp76 = tl.where(tmp12, tmp42, tmp75)
            tl.store(out_ptr1 + (r0_2 + 512*x3), tmp76, r0_mask & xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 512
        R0_BLOCK_1: tl.constexpr = 512
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK_1
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_1
        r0_index = tl.arange(0, R0_BLOCK_1)[None, :]
        r0_offset = 0
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_6 = r0_index
        x4 = (xindex % 2)
        x5 = xindex // 2
        x7 = xindex
        tmp77 = tl.load(in_ptr0 + (8192 + r0_6 + 512*x4 + 10240*x5), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp78 = tmp77.to(tl.float32)
        tmp79 = tmp78 * tmp78
        tmp80 = tl.broadcast_to(tmp79, [XBLOCK, R0_BLOCK_1])
        tmp82 = tl.where(r0_mask & xmask, tmp80, 0)
        tmp83 = tl.sum(tmp82, 1)[:, None].to(tl.float32)
        tmp84 = (r0_6).to(tl.int32)
        tmp85 = tl.full([1, 1], 0, tl.int64)
        tmp86 = tmp84 >= tmp85
        tmp87 = (r0_6).to(tl.int64)
        tmp88 = (tmp87).to(tl.int64)
        tmp89 = tl.full([1, 1], 256, tl.int64)
        tmp90 = tmp88 < tmp89
        tmp91 = tl.load(in_ptr0 + (8192 + 512*x4 + 10240*x5 + (r0_6)), r0_mask & tmp90 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp92 = tmp91.to(tl.float32)
        tmp93 = tl.full([1, 1], 512.0, tl.float32)
        tmp94 = (tmp83 / tmp93)
        tmp95 = tl.full([1, 1], 1e-06, tl.float32)
        tmp96 = tmp94 + tmp95
        tmp97 = libdevice.rsqrt(tmp96)
        tmp98 = tmp92 * tmp97
        tmp99 = tmp98.to(tl.float32)
        tmp100 = tl.load(in_ptr4 + (tl.broadcast_to(r0_6, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp90 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp101 = tmp99 * tmp100
        tmp102 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp90 & xmask, eviction_policy='evict_last', other=0.0)
        tmp103 = (tl.full([1, 1], 262144, tl.int32)).to(tl.int32)
        tmp104 = tmp102 + tmp103
        tmp105 = tmp102 < 0
        tmp106 = tl.where(tmp105, tmp104, tmp102)
        tl.device_assert(((0 <= tl.broadcast_to(tmp106, [XBLOCK, R0_BLOCK_1])) & (tl.broadcast_to(tmp106, [XBLOCK, R0_BLOCK_1]) < 262144)) | ~(r0_mask & tmp90 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp106, [XBLOCK, R0_BLOCK_1]) < 262144")
        tmp108 = tl.load(in_ptr3 + (tl.broadcast_to(512*tmp106 + (r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp90 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp109 = tmp101 * tmp108
        tmp110 = tl.load(in_ptr0 + (8448 + 512*x4 + 10240*x5 + (r0_6)), r0_mask & tmp90 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp111 = tmp110.to(tl.float32)
        tmp112 = tmp111 * tmp97
        tmp113 = tmp112.to(tl.float32)
        tmp114 = tl.load(in_ptr4 + (tl.broadcast_to(256 + (r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp90 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp115 = tmp113 * tmp114
        tmp116 = tl.load(in_ptr3 + (tl.broadcast_to(256 + 512*tmp106 + (r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp90 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp117 = tmp115 * tmp116
        tmp118 = tmp109 - tmp117
        tmp119 = tl.full(tmp118.shape, 0.0, tmp118.dtype)
        tmp120 = tl.where(tmp90, tmp118, tmp119)
        tmp121 = tmp84 >= tmp89
        tmp122 = tl.full([1, 1], 512, tl.int64)
        tmp123 = tmp84 < tmp122
        tmp124 = tl.load(in_ptr0 + (8448 + 512*x4 + 10240*x5 + ((-256) + r0_6)), r0_mask & tmp121 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp125 = tmp124.to(tl.float32)
        tmp126 = tl.full([1, 1], 512.0, tl.float32)
        tmp127 = (tmp83 / tmp126)
        tmp128 = tl.full([1, 1], 1e-06, tl.float32)
        tmp129 = tmp127 + tmp128
        tmp130 = libdevice.rsqrt(tmp129)
        tmp131 = tmp125 * tmp130
        tmp132 = tmp131.to(tl.float32)
        tmp133 = tl.load(in_ptr4 + (tl.broadcast_to(256 + ((-256) + r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp121 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp134 = tmp132 * tmp133
        tmp135 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp121 & xmask, eviction_policy='evict_last', other=0.0)
        tmp136 = (tl.full([1, 1], 262144, tl.int32)).to(tl.int32)
        tmp137 = tmp135 + tmp136
        tmp138 = tmp135 < 0
        tmp139 = tl.where(tmp138, tmp137, tmp135)
        tl.device_assert(((0 <= tl.broadcast_to(tmp139, [XBLOCK, R0_BLOCK_1])) & (tl.broadcast_to(tmp139, [XBLOCK, R0_BLOCK_1]) < 262144)) | ~(r0_mask & tmp121 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp139, [XBLOCK, R0_BLOCK_1]) < 262144")
        tmp141 = tl.load(in_ptr3 + (tl.broadcast_to(512*tmp139 + ((-256) + r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp121 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp142 = tmp134 * tmp141
        tmp143 = tl.load(in_ptr0 + (8192 + 512*x4 + 10240*x5 + ((-256) + r0_6)), r0_mask & tmp121 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp144 = tmp143.to(tl.float32)
        tmp145 = tmp144 * tmp130
        tmp146 = tmp145.to(tl.float32)
        tmp147 = tl.load(in_ptr4 + (tl.broadcast_to((-256) + r0_6, [XBLOCK, R0_BLOCK_1])), r0_mask & tmp121 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp148 = tmp146 * tmp147
        tmp149 = tl.load(in_ptr3 + (tl.broadcast_to(256 + 512*tmp139 + ((-256) + r0_6), [XBLOCK, R0_BLOCK_1])), r0_mask & tmp121 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp150 = tmp148 * tmp149
        tmp151 = tmp142 + tmp150
        tmp152 = tl.full(tmp151.shape, 0.0, tmp151.dtype)
        tmp153 = tl.where(tmp121, tmp151, tmp152)
        tmp154 = tl.where(tmp90, tmp120, tmp153)
        tl.store(out_ptr3 + (r0_6 + 512*x7), tmp154, r0_mask & xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        r0_numel = 512
        R0_BLOCK_2: tl.constexpr = 512
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK_2
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_2
        r0_index = tl.arange(0, R0_BLOCK_2)[None, :]
        r0_offset = 0
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_10 = r0_index
        x8 = (xindex % 2)
        x9 = xindex // 2
        x11 = xindex
        tmp155 = tl.load(in_ptr0 + (9216 + r0_10 + 512*x8 + 10240*x9), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp156 = tmp155.to(tl.float32)
        tmp157 = tmp156 * tmp156
        tmp158 = tl.broadcast_to(tmp157, [XBLOCK, R0_BLOCK_2])
        tmp160 = tl.where(r0_mask & xmask, tmp158, 0)
        tmp161 = tl.sum(tmp160, 1)[:, None].to(tl.float32)
        tmp162 = tl.full([1, 1], 512.0, tl.float32)
        tmp163 = (tmp161 / tmp162)
        tmp164 = tl.full([1, 1], 1e-06, tl.float32)
        tmp165 = tmp163 + tmp164
        tmp166 = libdevice.rsqrt(tmp165)
        tmp167 = tmp156 * tmp166
        tmp168 = tmp167.to(tl.float32)
        tl.store(out_ptr5 + (r0_10 + 512*x11), tmp168, r0_mask & xmask)
    else:
        pass


def get_args():
    arg_0 = rand_strided((2496, 10240), (10240, 1), device='cuda:3', dtype=torch.bfloat16)
    arg_1 = rand_strided((512,), (1,), device='cuda:3', dtype=torch.bfloat16)
    arg_2 = rand_strided((2496,), (1,), device='cuda:3', dtype=torch.int64)
    arg_3 = rand_strided((262144, 512), (512, 1), device='cuda:3', dtype=torch.bfloat16)
    arg_4 = rand_strided((512,), (1,), device='cuda:3', dtype=torch.bfloat16)
    arg_5 = rand_strided((2496, 16, 512), (8192, 512, 1), device='cuda:3', dtype=torch.bfloat16)
    arg_6 = rand_strided((2496, 2, 512), (1024, 512, 1), device='cuda:3', dtype=torch.bfloat16)
    arg_7 = rand_strided((2496, 2, 512), (1024, 512, 1), device='cuda:3', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, 39936, 4992, 4992,


def call(args):
    with torch.cuda._DeviceGuard(3):
        torch.cuda.set_device(3)
        raw_stream3 = get_raw_stream(3)
        triton_red_fused_3.run(*args, stream=raw_stream3)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(3):
        torch.cuda.set_device(3)
        return triton_red_fused_3.benchmark_all_configs(*args)


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark(call, fn_args=(args,), device='cuda',rep=40)
    num_gb = 0.47032832
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
