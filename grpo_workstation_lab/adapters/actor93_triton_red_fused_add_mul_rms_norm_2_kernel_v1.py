"""Literal actor93 compiled body; passive boundsource extraction, GPU import only."""
import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice

@triton.jit
def triton_red_fused_add_mul_rms_norm_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    tmp22 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr6 + (0)).to(tl.float32)
    tmp47 = tl.broadcast_to(tmp46, [1, 1])
    _tmp56 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp6 = tl.load(in_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp16 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp20 = tl.load(in_ptr2 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp33 = tl.load(in_ptr5 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tl.full([1, 1], 5376.0, tl.float32)
        tmp9 = (tmp4 / tmp8)
        tmp10 = tl.full([1, 1], 1e-06, tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = libdevice.rsqrt(tmp11)
        tmp13 = tmp7 * tmp12
        tmp14 = tmp13.to(tl.bfloat16)
        tmp15 = tmp14.to(tl.float32)
        tmp17 = tmp15 * tmp16
        tmp18 = tmp17.to(tl.bfloat16)
        tmp19 = tmp18.to(tl.float32)
        tmp21 = tmp20.to(tl.float32)
        tmp23 = (tmp22 / tmp8)
        tmp24 = tmp23 + tmp10
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp21 * tmp25
        tmp27 = tmp26.to(tl.bfloat16)
        tmp28 = tmp27.to(tl.float32)
        tmp30 = tmp28 * tmp29
        tmp31 = tmp30.to(tl.bfloat16)
        tmp32 = tmp31.to(tl.float32)
        tmp34 = tmp33.to(tl.bfloat16)
        tmp35 = tmp34.to(tl.float32)
        tmp36 = tmp32 + tmp35
        tmp37 = tmp36.to(tl.bfloat16)
        tmp38 = tmp37.to(tl.float32)
        tmp39 = tmp38.to(tl.bfloat16)
        tmp40 = tmp39.to(tl.float32)
        tmp41 = tmp19 + tmp40
        tmp42 = tmp41.to(tl.bfloat16)
        tmp43 = tmp42.to(tl.float32)
        tmp44 = tmp43.to(tl.bfloat16)
        tmp45 = tmp44.to(tl.float32)
        tmp48 = tmp47.to(tl.bfloat16)
        tmp49 = tmp48.to(tl.float32)
        tmp50 = tmp45 * tmp49
        tmp51 = tmp50.to(tl.bfloat16)
        tmp52 = tmp51.to(tl.float32)
        tmp53 = tmp52.to(tl.float32)
        tmp54 = tmp53 * tmp53
        tmp55 = tl.broadcast_to(tmp54, [XBLOCK, R0_BLOCK])
        tmp57 = _tmp56 + tmp55
        _tmp56 = tl.where(r0_mask & xmask, tmp57, _tmp56)
        tl.store(in_out_ptr0 + (r0_1 + 5376*x0), tmp52, r0_mask & xmask)
    tmp56 = tl.sum(_tmp56, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp58 = tl.load(in_out_ptr0 + (r0_1 + 5376*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp68 = tl.load(in_ptr7 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp59 = tmp58.to(tl.float32)
        tmp60 = tl.full([1, 1], 5376.0, tl.float32)
        tmp61 = (tmp56 / tmp60)
        tmp62 = tl.full([1, 1], 1e-06, tl.float32)
        tmp63 = tmp61 + tmp62
        tmp64 = libdevice.rsqrt(tmp63)
        tmp65 = tmp59 * tmp64
        tmp66 = tmp65.to(tl.bfloat16)
        tmp67 = tmp66.to(tl.float32)
        tmp69 = tmp67 * tmp68
        tl.store(out_ptr2 + (r0_1 + 5376*x0), tmp69, r0_mask & xmask)
