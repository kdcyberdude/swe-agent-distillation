"""Byte-copy ABI for original GDN accepted-column state restoration.

No dtype conversion or recurrence arithmetic. Segments describe the native SD
tail copy, or the native fused DS row copies. GPU execution is unimplemented.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CopySegment:
    state_kind: str
    source_block: int
    source_byte_offset: int
    destination_block: int
    destination_byte_offset: int
    bytes: int


def accepted_state_copy(block_ids, running_column, destination_column,
                        native_num_accepted_tokens, *, conv_layout='SD'):
    if type(native_num_accepted_tokens) is not int or not 1 <= native_num_accepted_tokens <= 5:
        raise ValueError('Native accepted count includes correction/bonus and must be1..5')
    offset = native_num_accepted_tokens - 1
    if (conv_layout not in ('SD','DS') or running_column < 0 or destination_column < 0 or
            running_column + offset >= len(block_ids) or destination_column >= len(block_ids) or
            any(type(v) is not int or v <= 0 for v in block_ids)):
        raise ValueError('Require actual valid non-null state blocks and declared native conv layout')
    source, destination = block_ids[running_column], block_ids[destination_column]
    width, dim = 7, 10240  # kernel4-1 + MTP4; original TP1 packed qkv channels.
    if conv_layout == 'SD':
        segments = [CopySegment('conv_bfloat16',source,offset*dim*2,destination,0,(width-offset)*dim*2)]
    else:
        segments = [CopySegment('conv_bfloat16',source,(i*width+offset)*2,destination,i*width*2,(width-offset)*2)
                    for i in range(dim)]
    # Original FP32 state is [48 value heads,128 value-dim,128 key-dim].
    segments.append(CopySegment('recurrent_float32',block_ids[running_column+offset],0,destination,0,48*128*128*4))
    return tuple(segments)
