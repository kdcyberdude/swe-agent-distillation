"""Literal actual PP0 compiled QKnorm/RoPE body; synthetic diagnostic only."""

import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice

@triton.jit
def triton_red_fused_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr3, out_ptr5, xnumel_0, xnumel_1, xnumel_2, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
        x0 = (xindex % 32)
        x1 = xindex // 32
        _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x3 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            tmp0 = tl.load(in_ptr0 + (r0_2 + 256*x0 + 16384*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
            tmp11 = tl.full([1, 1], 128, tl.int64)
            tmp12 = tmp10 < tmp11
            tmp13 = tl.load(in_ptr0 + (256*x0 + 16384*x1 + (r0_2)), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp14 = tmp13.to(tl.float32)
            tmp15 = tl.full([1, 1], 256.0, tl.float32)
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
            tmp30 = tl.load(in_ptr3 + (tl.broadcast_to(256*tmp28 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp31 = tmp23 * tmp30
            tmp32 = tl.load(in_ptr0 + (128 + 256*x0 + 16384*x1 + (r0_2)), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp33 = tmp32.to(tl.float32)
            tmp34 = tmp33 * tmp19
            tmp35 = tmp34.to(tl.float32)
            tmp36 = tl.load(in_ptr1 + (tl.broadcast_to(128 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp37 = tmp35 * tmp36
            tmp38 = tl.load(in_ptr3 + (tl.broadcast_to(128 + 256*tmp28 + (r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp39 = tmp37 * tmp38
            tmp40 = tmp31 - tmp39
            tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
            tmp42 = tl.where(tmp12, tmp40, tmp41)
            tmp43 = tmp6 >= tmp11
            tmp44 = tl.full([1, 1], 256, tl.int64)
            tmp45 = tmp6 < tmp44
            tmp46 = tl.load(in_ptr0 + (128 + 256*x0 + 16384*x1 + ((-128) + r0_2)), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp47 = tmp46.to(tl.float32)
            tmp48 = tl.full([1, 1], 256.0, tl.float32)
            tmp49 = (tmp4 / tmp48)
            tmp50 = tl.full([1, 1], 1e-06, tl.float32)
            tmp51 = tmp49 + tmp50
            tmp52 = libdevice.rsqrt(tmp51)
            tmp53 = tmp47 * tmp52
            tmp54 = tmp53.to(tl.float32)
            tmp55 = tl.load(in_ptr1 + (tl.broadcast_to(128 + ((-128) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp56 = tmp54 * tmp55
            tmp57 = tl.load(in_ptr2 + (tl.broadcast_to(x1, [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0)
            tmp58 = (tl.full([1, 1], 262144, tl.int32)).to(tl.int32)
            tmp59 = tmp57 + tmp58
            tmp60 = tmp57 < 0
            tmp61 = tl.where(tmp60, tmp59, tmp57)
            tl.device_assert(((0 <= tl.broadcast_to(tmp61, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp61, [XBLOCK, R0_BLOCK]) < 262144)) | ~(r0_mask & tmp43 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp61, [XBLOCK, R0_BLOCK]) < 262144")
            tmp63 = tl.load(in_ptr3 + (tl.broadcast_to(256*tmp61 + ((-128) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp64 = tmp56 * tmp63
            tmp65 = tl.load(in_ptr0 + (256*x0 + 16384*x1 + ((-128) + r0_2)), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp66 = tmp65.to(tl.float32)
            tmp67 = tmp66 * tmp52
            tmp68 = tmp67.to(tl.float32)
            tmp69 = tl.load(in_ptr1 + (tl.broadcast_to((-128) + r0_2, [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp70 = tmp68 * tmp69
            tmp71 = tl.load(in_ptr3 + (tl.broadcast_to(128 + 256*tmp61 + ((-128) + r0_2), [XBLOCK, R0_BLOCK])), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp72 = tmp70 * tmp71
            tmp73 = tmp64 + tmp72
            tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
            tmp75 = tl.where(tmp43, tmp73, tmp74)
            tmp76 = tl.where(tmp12, tmp42, tmp75)
            tl.store(out_ptr1 + (r0_2 + 256*x3), tmp76, r0_mask & xmask)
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
        x4 = (xindex % 16)
        x5 = xindex // 16
        _tmp81 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x7 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_6 = r0_index
            tmp77 = tl.load(in_ptr0 + (8192 + r0_6 + 256*x4 + 16384*x5), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp78 = tmp77.to(tl.float32)
            tmp79 = tmp78 * tmp78
            tmp80 = tl.broadcast_to(tmp79, [XBLOCK, R0_BLOCK])
            tmp82 = _tmp81 + tmp80
            _tmp81 = tl.where(r0_mask & xmask, tmp82, _tmp81)
        tmp81 = tl.sum(_tmp81, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_6 = r0_index
            tmp83 = (r0_6).to(tl.int32)
            tmp84 = tl.full([1, 1], 0, tl.int64)
            tmp85 = tmp83 >= tmp84
            tmp86 = (r0_6).to(tl.int64)
            tmp87 = (tmp86).to(tl.int64)
            tmp88 = tl.full([1, 1], 128, tl.int64)
            tmp89 = tmp87 < tmp88
            tmp90 = tl.load(in_ptr0 + (8192 + 256*x4 + 16384*x5 + (r0_6)), r0_mask & tmp89 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp91 = tmp90.to(tl.float32)
            tmp92 = tl.full([1, 1], 256.0, tl.float32)
            tmp93 = (tmp81 / tmp92)
            tmp94 = tl.full([1, 1], 1e-06, tl.float32)
            tmp95 = tmp93 + tmp94
            tmp96 = libdevice.rsqrt(tmp95)
            tmp97 = tmp91 * tmp96
            tmp98 = tmp97.to(tl.float32)
            tmp99 = tl.load(in_ptr4 + (tl.broadcast_to(r0_6, [XBLOCK, R0_BLOCK])), r0_mask & tmp89 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp100 = tmp98 * tmp99
            tmp101 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK])), r0_mask & tmp89 & xmask, eviction_policy='evict_last', other=0.0)
            tmp102 = (tl.full([1, 1], 262144, tl.int32)).to(tl.int32)
            tmp103 = tmp101 + tmp102
            tmp104 = tmp101 < 0
            tmp105 = tl.where(tmp104, tmp103, tmp101)
            tl.device_assert(((0 <= tl.broadcast_to(tmp105, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp105, [XBLOCK, R0_BLOCK]) < 262144)) | ~(r0_mask & tmp89 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp105, [XBLOCK, R0_BLOCK]) < 262144")
            tmp107 = tl.load(in_ptr3 + (tl.broadcast_to(256*tmp105 + (r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp89 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp108 = tmp100 * tmp107
            tmp109 = tl.load(in_ptr0 + (8320 + 256*x4 + 16384*x5 + (r0_6)), r0_mask & tmp89 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp110 = tmp109.to(tl.float32)
            tmp111 = tmp110 * tmp96
            tmp112 = tmp111.to(tl.float32)
            tmp113 = tl.load(in_ptr4 + (tl.broadcast_to(128 + (r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp89 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp114 = tmp112 * tmp113
            tmp115 = tl.load(in_ptr3 + (tl.broadcast_to(128 + 256*tmp105 + (r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp89 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp116 = tmp114 * tmp115
            tmp117 = tmp108 - tmp116
            tmp118 = tl.full(tmp117.shape, 0.0, tmp117.dtype)
            tmp119 = tl.where(tmp89, tmp117, tmp118)
            tmp120 = tmp83 >= tmp88
            tmp121 = tl.full([1, 1], 256, tl.int64)
            tmp122 = tmp83 < tmp121
            tmp123 = tl.load(in_ptr0 + (8320 + 256*x4 + 16384*x5 + ((-128) + r0_6)), r0_mask & tmp120 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp124 = tmp123.to(tl.float32)
            tmp125 = tl.full([1, 1], 256.0, tl.float32)
            tmp126 = (tmp81 / tmp125)
            tmp127 = tl.full([1, 1], 1e-06, tl.float32)
            tmp128 = tmp126 + tmp127
            tmp129 = libdevice.rsqrt(tmp128)
            tmp130 = tmp124 * tmp129
            tmp131 = tmp130.to(tl.float32)
            tmp132 = tl.load(in_ptr4 + (tl.broadcast_to(128 + ((-128) + r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp120 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp133 = tmp131 * tmp132
            tmp134 = tl.load(in_ptr2 + (tl.broadcast_to(x5, [XBLOCK, R0_BLOCK])), r0_mask & tmp120 & xmask, eviction_policy='evict_last', other=0.0)
            tmp135 = (tl.full([1, 1], 262144, tl.int32)).to(tl.int32)
            tmp136 = tmp134 + tmp135
            tmp137 = tmp134 < 0
            tmp138 = tl.where(tmp137, tmp136, tmp134)
            tl.device_assert(((0 <= tl.broadcast_to(tmp138, [XBLOCK, R0_BLOCK])) & (tl.broadcast_to(tmp138, [XBLOCK, R0_BLOCK]) < 262144)) | ~(r0_mask & tmp120 & xmask), "index out of bounds: 0 <= tl.broadcast_to(tmp138, [XBLOCK, R0_BLOCK]) < 262144")
            tmp140 = tl.load(in_ptr3 + (tl.broadcast_to(256*tmp138 + ((-128) + r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp120 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp141 = tmp133 * tmp140
            tmp142 = tl.load(in_ptr0 + (8192 + 256*x4 + 16384*x5 + ((-128) + r0_6)), r0_mask & tmp120 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp143 = tmp142.to(tl.float32)
            tmp144 = tmp143 * tmp129
            tmp145 = tmp144.to(tl.float32)
            tmp146 = tl.load(in_ptr4 + (tl.broadcast_to((-128) + r0_6, [XBLOCK, R0_BLOCK])), r0_mask & tmp120 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp147 = tmp145 * tmp146
            tmp148 = tl.load(in_ptr3 + (tl.broadcast_to(128 + 256*tmp138 + ((-128) + r0_6), [XBLOCK, R0_BLOCK])), r0_mask & tmp120 & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp149 = tmp147 * tmp148
            tmp150 = tmp141 + tmp149
            tmp151 = tl.full(tmp150.shape, 0.0, tmp150.dtype)
            tmp152 = tl.where(tmp120, tmp150, tmp151)
            tmp153 = tl.where(tmp89, tmp119, tmp152)
            tl.store(out_ptr3 + (r0_6 + 256*x7), tmp153, r0_mask & xmask)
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
        x8 = (xindex % 16)
        x9 = xindex // 16
        _tmp158 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
        x11 = xindex
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_10 = r0_index
            tmp154 = tl.load(in_ptr0 + (12288 + r0_10 + 256*x8 + 16384*x9), r0_mask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp155 = tmp154.to(tl.float32)
            tmp156 = tmp155 * tmp155
            tmp157 = tl.broadcast_to(tmp156, [XBLOCK, R0_BLOCK])
            tmp159 = _tmp158 + tmp157
            _tmp158 = tl.where(r0_mask & xmask, tmp159, _tmp158)
        tmp158 = tl.sum(_tmp158, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_10 = r0_index
            tmp160 = tl.load(in_ptr0 + (12288 + r0_10 + 256*x8 + 16384*x9), r0_mask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
            tmp161 = tmp160.to(tl.float32)
            tmp162 = tl.full([1, 1], 256.0, tl.float32)
            tmp163 = (tmp158 / tmp162)
            tmp164 = tl.full([1, 1], 1e-06, tl.float32)
            tmp165 = tmp163 + tmp164
            tmp166 = libdevice.rsqrt(tmp165)
            tmp167 = tmp161 * tmp166
            tmp168 = tmp167.to(tl.float32)
            tl.store(out_ptr5 + (r0_10 + 256*x11), tmp168, r0_mask & xmask)
    else:
        pass
