"""Literal actual93 reductions and pre-RoPE weighted endpoint slices; GPU import only."""
import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice

@triton.jit
def actor93_sum_v_256(in_ptr0, out_ptr0, out_ptr1, out_ptr3, xnumel_0, xnumel_1, xnumel_2, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    num_xblocks_2 = num_xblocks_1 + tl.cdiv(xnumel_2, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        r0_numel = 256
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_0
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x0 = xindex % 32
        x1 = xindex // 32
        _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x3 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            tmp0 = tl.load(in_ptr0 + (r0_2 + 256 * x0 + 16384 * x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp1 = tmp0.to(tl.float32)
            tmp2 = tmp1 * tmp1
            tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
            tmp5 = _tmp4 + tmp3
            _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
        tmp4 = tl.sum(_tmp4, 1)[:, None]
        tl.store(out_ptr0 + x3, tmp4, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        r0_numel = 256
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_1
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x4 = xindex % 16
        x5 = xindex // 16
        _tmp10 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x7 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_6 = r0_index
            tmp6 = tl.load(in_ptr0 + (8192 + r0_6 + 256 * x4 + 16384 * x5), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp7 = tmp6.to(tl.float32)
            tmp8 = tmp7 * tmp7
            tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
            tmp11 = _tmp10 + tmp9
            _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp10 = tl.sum(_tmp10, 1)[:, None]
        tl.store(out_ptr1 + x7, tmp10, xmask)
    elif pid < num_xblocks_2:
        pid_offset = pid - num_xblocks_1
        r0_numel = 256
        rnumel = r0_numel
        RBLOCK: tl.constexpr = R0_BLOCK
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = xindex < xnumel_2
        r0_base = tl.arange(0, R0_BLOCK)[None, :]
        rbase = r0_base
        x8 = xindex % 16
        x9 = xindex // 16
        _tmp16 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x11 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_10 = r0_index
            tmp12 = tl.load(in_ptr0 + (12288 + r0_10 + 256 * x8 + 16384 * x9), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp13 = tmp12.to(tl.float32)
            tmp14 = tmp13 * tmp13
            tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
            tmp17 = _tmp16 + tmp15
            _tmp16 = tl.where(r0_mask & xmask, tmp17, _tmp16)
        tmp16 = tl.sum(_tmp16, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_10 = r0_index
            tmp18 = tl.load(in_ptr0 + (12288 + r0_10 + 256 * x8 + 16384 * x9), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp19 = tmp18.to(tl.float32)
            tmp20 = tl.full([1, 1], 256.0, tl.float32)
            tmp21 = tmp16 / tmp20
            tmp22 = tl.full([1, 1], 1e-06, tl.float32)
            tmp23 = tmp21 + tmp22
            tmp24 = libdevice.rsqrt(tmp23)
            tmp25 = tmp19 * tmp24
            tmp26 = tmp25.to(tl.bfloat16)
            tmp27 = tmp26.to(tl.float32)
            tl.store(out_ptr3 + (r0_10 + 256 * x11), tmp27, r0_mask & xmask)
    else:
        pass

@triton.jit
def actor93_weighted_qk_256(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel_0, xnumel_1, XBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_0
        x0 = xindex % 128
        x1 = xindex // 128 % 16
        x2 = xindex // 2048
        x3 = xindex // 128
        tmp0 = tl.load(in_ptr0 + (8192 + x0 + 256 * x1 + 16384 * x2), xmask).to(tl.float32)
        tmp2 = tl.load(in_ptr1 + x3, xmask, eviction_policy='evict_last')
        tmp11 = tl.load(in_ptr2 + x0, xmask, eviction_policy='evict_last').to(tl.float32)
        tmp29 = tl.load(in_ptr0 + (8320 + x0 + 256 * x1 + 16384 * x2), xmask).to(tl.float32)
        tmp34 = tl.load(in_ptr2 + (128 + x0), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tl.full([1], 256.0, tl.float32)
        tmp4 = tmp2 / tmp3
        tmp5 = tl.full([1], 1e-06, tl.float32)
        tmp6 = tmp4 + tmp5
        tmp7 = libdevice.rsqrt(tmp6)
        tmp8 = tmp1 * tmp7
        tmp9 = tmp8.to(tl.bfloat16)
        tmp10 = tmp9.to(tl.float32)
        tmp12 = tmp10 * tmp11
        tmp13 = tmp12.to(tl.bfloat16)
        tmp14 = tmp13.to(tl.float32)
        tmp30 = tmp29.to(tl.float32)
        tmp31 = tmp30 * tmp7
        tmp32 = tmp31.to(tl.bfloat16)
        tmp33 = tmp32.to(tl.float32)
        tmp35 = tmp33 * tmp34
        tmp36 = tmp35.to(tl.bfloat16)
        tmp37 = tmp36.to(tl.float32)
        tl.store(out_ptr0 + (x0 + 256 * x3), tmp14, xmask)
        tl.store(out_ptr1 + (x0 + 256 * x3), tmp37, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_1
        x4 = xindex % 128
        x5 = xindex // 128 % 32
        x6 = xindex // 4096
        x7 = xindex // 128
        tmp62 = tl.load(in_ptr0 + (x4 + 256 * x5 + 16384 * x6), xmask).to(tl.float32)
        tmp64 = tl.load(in_ptr5 + x7, xmask, eviction_policy='evict_last')
        tmp73 = tl.load(in_ptr6 + x4, xmask, eviction_policy='evict_last').to(tl.float32)
        tmp91 = tl.load(in_ptr0 + (128 + x4 + 256 * x5 + 16384 * x6), xmask).to(tl.float32)
        tmp96 = tl.load(in_ptr6 + (128 + x4), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp63 = tmp62.to(tl.float32)
        tmp65 = tl.full([1], 256.0, tl.float32)
        tmp66 = tmp64 / tmp65
        tmp67 = tl.full([1], 1e-06, tl.float32)
        tmp68 = tmp66 + tmp67
        tmp69 = libdevice.rsqrt(tmp68)
        tmp70 = tmp63 * tmp69
        tmp71 = tmp70.to(tl.bfloat16)
        tmp72 = tmp71.to(tl.float32)
        tmp74 = tmp72 * tmp73
        tmp75 = tmp74.to(tl.bfloat16)
        tmp76 = tmp75.to(tl.float32)
        tmp92 = tmp91.to(tl.float32)
        tmp93 = tmp92 * tmp69
        tmp94 = tmp93.to(tl.bfloat16)
        tmp95 = tmp94.to(tl.float32)
        tmp97 = tmp95 * tmp96
        tmp98 = tmp97.to(tl.bfloat16)
        tmp99 = tmp98.to(tl.float32)
        tl.store(out_ptr2 + (x4 + 256 * x7), tmp76, xmask)
        tl.store(out_ptr3 + (x4 + 256 * x7), tmp99, xmask)
    else:
        pass

@triton.jit
def actor93_sum_v_512(in_ptr0, out_ptr0, out_ptr1, out_ptr3, xnumel_0, xnumel_1, xnumel_2, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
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
        x0 = xindex % 32
        x1 = xindex // 32
        _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x3 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            tmp0 = tl.load(in_ptr0 + (r0_2 + 512 * x0 + 20480 * x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp1 = tmp0.to(tl.float32)
            tmp2 = tmp1 * tmp1
            tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
            tmp5 = _tmp4 + tmp3
            _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
        tmp4 = tl.sum(_tmp4, 1)[:, None]
        tl.store(out_ptr0 + x3, tmp4, xmask)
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
        x4 = xindex % 4
        x5 = xindex // 4
        x7 = xindex
        tmp6 = tl.load(in_ptr0 + (16384 + r0_6 + 512 * x4 + 20480 * x5), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK_1])
        tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
        tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
        tl.store(out_ptr1 + x7, tmp12, xmask)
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
        x8 = xindex % 4
        x9 = xindex // 4
        x11 = xindex
        tmp13 = tl.load(in_ptr0 + (18432 + r0_10 + 512 * x8 + 20480 * x9), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tmp13.to(tl.float32)
        tmp15 = tmp14 * tmp14
        tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK_2])
        tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
        tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
        tmp20 = tl.full([1, 1], 512.0, tl.float32)
        tmp21 = tmp19 / tmp20
        tmp22 = tl.full([1, 1], 1e-06, tl.float32)
        tmp23 = tmp21 + tmp22
        tmp24 = libdevice.rsqrt(tmp23)
        tmp25 = tmp14 * tmp24
        tmp26 = tmp25.to(tl.bfloat16)
        tmp27 = tmp26.to(tl.float32)
        tl.store(out_ptr3 + (r0_10 + 512 * x11), tmp27, r0_mask & xmask)
    else:
        pass

@triton.jit
def actor93_weighted_qk_512(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel_0, xnumel_1, XBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_xblocks_0 = tl.cdiv(xnumel_0, XBLOCK)
    num_xblocks_1 = num_xblocks_0 + tl.cdiv(xnumel_1, XBLOCK)
    if pid < num_xblocks_0:
        pid_offset = pid
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_0
        x0 = xindex % 256
        x1 = xindex // 256 % 4
        x2 = xindex // 1024
        x3 = xindex // 256
        tmp0 = tl.load(in_ptr0 + (16384 + x0 + 512 * x1 + 20480 * x2), xmask).to(tl.float32)
        tmp2 = tl.load(in_ptr1 + x3, xmask, eviction_policy='evict_last')
        tmp11 = tl.load(in_ptr2 + x0, xmask, eviction_policy='evict_last').to(tl.float32)
        tmp29 = tl.load(in_ptr0 + (16640 + x0 + 512 * x1 + 20480 * x2), xmask).to(tl.float32)
        tmp34 = tl.load(in_ptr2 + (256 + x0), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tl.full([1], 512.0, tl.float32)
        tmp4 = tmp2 / tmp3
        tmp5 = tl.full([1], 1e-06, tl.float32)
        tmp6 = tmp4 + tmp5
        tmp7 = libdevice.rsqrt(tmp6)
        tmp8 = tmp1 * tmp7
        tmp9 = tmp8.to(tl.bfloat16)
        tmp10 = tmp9.to(tl.float32)
        tmp12 = tmp10 * tmp11
        tmp13 = tmp12.to(tl.bfloat16)
        tmp14 = tmp13.to(tl.float32)
        tmp30 = tmp29.to(tl.float32)
        tmp31 = tmp30 * tmp7
        tmp32 = tmp31.to(tl.bfloat16)
        tmp33 = tmp32.to(tl.float32)
        tmp35 = tmp33 * tmp34
        tmp36 = tmp35.to(tl.bfloat16)
        tmp37 = tmp36.to(tl.float32)
        tl.store(out_ptr0 + (x0 + 512 * x3), tmp14, xmask)
        tl.store(out_ptr1 + (x0 + 512 * x3), tmp37, xmask)
    elif pid < num_xblocks_1:
        pid_offset = pid - num_xblocks_0
        xoffset = pid_offset * XBLOCK
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = xindex < xnumel_1
        x4 = xindex % 256
        x5 = xindex // 256 % 32
        x6 = xindex // 8192
        x7 = xindex // 256
        tmp62 = tl.load(in_ptr0 + (x4 + 512 * x5 + 20480 * x6), xmask).to(tl.float32)
        tmp64 = tl.load(in_ptr5 + x7, xmask, eviction_policy='evict_last')
        tmp73 = tl.load(in_ptr6 + x4, xmask, eviction_policy='evict_last').to(tl.float32)
        tmp91 = tl.load(in_ptr0 + (256 + x4 + 512 * x5 + 20480 * x6), xmask).to(tl.float32)
        tmp96 = tl.load(in_ptr6 + (256 + x4), xmask, eviction_policy='evict_last').to(tl.float32)
        tmp63 = tmp62.to(tl.float32)
        tmp65 = tl.full([1], 512.0, tl.float32)
        tmp66 = tmp64 / tmp65
        tmp67 = tl.full([1], 1e-06, tl.float32)
        tmp68 = tmp66 + tmp67
        tmp69 = libdevice.rsqrt(tmp68)
        tmp70 = tmp63 * tmp69
        tmp71 = tmp70.to(tl.bfloat16)
        tmp72 = tmp71.to(tl.float32)
        tmp74 = tmp72 * tmp73
        tmp75 = tmp74.to(tl.bfloat16)
        tmp76 = tmp75.to(tl.float32)
        tmp92 = tmp91.to(tl.float32)
        tmp93 = tmp92 * tmp69
        tmp94 = tmp93.to(tl.bfloat16)
        tmp95 = tmp94.to(tl.float32)
        tmp97 = tmp95 * tmp96
        tmp98 = tmp97.to(tl.bfloat16)
        tmp99 = tmp98.to(tl.float32)
        tl.store(out_ptr2 + (x4 + 512 * x7), tmp76, xmask)
        tl.store(out_ptr3 + (x4 + 512 * x7), tmp99, xmask)
    else:
        pass
