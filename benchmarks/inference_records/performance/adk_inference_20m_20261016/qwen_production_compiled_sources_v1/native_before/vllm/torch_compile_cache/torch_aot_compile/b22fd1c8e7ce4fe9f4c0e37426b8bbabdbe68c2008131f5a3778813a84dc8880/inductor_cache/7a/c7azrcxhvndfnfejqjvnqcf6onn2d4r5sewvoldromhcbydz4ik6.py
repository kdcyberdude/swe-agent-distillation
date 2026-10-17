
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
