"""Default-off original layer-0 q-projection represented-weight reconstruction.

No imports, checkpoint reads, framework initialization or policy wiring here.
Root must supply admitted original packed/scales tensors and verify this helper
against the pinned compressed-tensors decompressor before using the result.
"""


def represented_q_weight(torch, packed, scales):
    """Invert original CT packing, not Marlin's repacked storage; BF16 [8192,5376]."""
    if (packed.dtype != torch.int32 or tuple(packed.shape) != (8192, 672)
            or scales.dtype != torch.bfloat16 or tuple(scales.shape) != (8192, 168)
            or packed.device != scales.device or packed.device.type != 'cuda'
            or packed.requires_grad or scales.requires_grad):
        raise ValueError('Exact original frozen layer-0 q packed/scales required')
    weight = torch.empty((8192, 5376), dtype=torch.bfloat16, device=packed.device)
    # Row tiling bounds temporary unpacking storage. BF16 multiply matches CT's
    # dequantize path: integer -> scale.dtype, multiply, retain scale.dtype.
    for start in range(0, 8192, 128):
        block = packed[start:start + 128]
        unpacked = torch.empty((128, 5376), dtype=torch.int8, device=packed.device)
        for nibble in range(8):
            unpacked[:, nibble::8] = ((block >> (4 * nibble)) & 15) - 8
        weight[start:start + 128] = (
            unpacked.reshape(128, 168, 32).to(torch.bfloat16)
            * scales[start:start + 128, :, None]).reshape(128, 5376)
    return weight


if __name__ == '__main__':
    print('DEFAULT_OFF: source-only preparation; original checkpoint/runtime admission required')
