"""Original compressed-tensors group32 INT4 contract; CPU oracle only.

Original packed checkpoint bytes and original BF16 scale bits remain inputs.
These helpers never turn a serving model into a dense-weight model. Native
Marlin-repacked bytes require their own ABI and are deliberately not decoded
as checkpoint-layout words.
"""
import math
import struct


def signed32(word):
    word &= 0xffffffff
    return word if word < 0x80000000 else word - 0x100000000


def pack8(values):
    if len(values) != 8 or any(type(v) is not int or not -8 <= v <= 7 for v in values):
        raise ValueError('Original signed int4 requires exactly8 values in[-8,7]')
    return signed32(sum((v+8) << (4*i) for i,v in enumerate(values)))


def unpack8(word):
    if type(word) is not int or not -0x80000000 <= word <= 0x7fffffff:
        raise ValueError('Require original signed I32 storage word')
    unsigned=word & 0xffffffff
    return tuple(((unsigned >> (4*i)) & 15)-8 for i in range(8))


def bf16_value(bits):
    if type(bits) is not int or not 0 <= bits <= 0xffff:
        raise ValueError('Require exact original BF16 scale bits')
    value=struct.unpack('<f',struct.pack('<I',bits << 16))[0]
    if not math.isfinite(value):raise ValueError('Non-finite original scale')
    return value


def bf16_round_bits(value):
    """Round an FP32-representable oracle value to BF16, ties to even."""
    word=struct.unpack('<I',struct.pack('<f',value))[0]
    if word & 0x7f800000 == 0x7f800000:
        raise ValueError('Non-finite BF16 oracle input')
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16) & 0xffff


def checkpoint_element(packed_row, scale_bits, k, *, layout='compressed_tensors_N_Kdiv8'):
    if layout != 'compressed_tensors_N_Kdiv8':
        raise ValueError('Native Marlin-repacked layout must not be decoded as checkpoint layout')
    if (type(k) is not int or k < 0 or k >= len(packed_row)*8 or
            len(packed_row)*8 % 32 or len(scale_bits)*32 != len(packed_row)*8):
        raise ValueError('Require exact original K and group32 scale coverage')
    q=unpack8(packed_row[k//8])[k%8]
    return q,bf16_value(scale_bits[k//32])


def oracle_dot(activation_bits, packed_row, scale_bits, *, rounded_dequant=False):
    """Small represented-input FP64 oracle; not native GEMM accumulation order."""
    if len(activation_bits)!=len(packed_row)*8:
        raise ValueError('Require identical full represented BF16 input')
    terms=[]
    for k,bits in enumerate(activation_bits):
        q,scale=checkpoint_element(packed_row,scale_bits,k)
        weight=q*scale
        if rounded_dequant:weight=bf16_value(bf16_round_bits(weight))
        terms.append(bf16_value(bits)*weight)
    return math.fsum(terms)


def marlin_group32_scale_permutation(scales_N_G):
    """Original scale-bit transpose then native grouped64-entry permutation.

    Returns flat kernel-layout scale bits and its[G,N]shape; no dtype cast.
    The checkpoint is[N,G], while Marlin first permutes dimensions to[G,N].
    """
    n=len(scales_N_G)
    if not n or not scales_N_G[0] or any(len(r)!=len(scales_N_G[0]) for r in scales_N_G):
        raise ValueError('Require rectangular original BF16 scale matrix')
    groups=len(scales_N_G[0])
    if groups<=1:raise ValueError('This grouped64 permutation requires group32<K; native single-group branch is a different permutation')
    flat=[scales_N_G[i][g] for g in range(groups) for i in range(n)]
    for bits in flat:bf16_value(bits)
    if len(flat)%64:raise ValueError('Original grouped Marlin scale permutation requires complete64-entry blocks')
    permutation=[i+8*j for i in range(8) for j in range(8)]
    out=tuple(flat[start+i] for start in range(0,len(flat),64) for i in permutation)
    return out,(groups,n)
