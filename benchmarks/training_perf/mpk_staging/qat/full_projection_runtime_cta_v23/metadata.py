"""Original per-task CTA metadata ABI oracle; stdlib, no GPU control mutation."""
import struct

def word(virtual_CTA,virtual_grid):
    if type(virtual_CTA)is not int or type(virtual_grid)is not int or not 1<=virtual_grid<=512 or not 0<=virtual_CTA<virtual_grid:raise ValueError('Original host-verified virtualCTA/grid')
    return struct.pack('<iI',virtual_CTA,0)
def fields(payload,virtual_grid):
    if len(payload)!=8:raise ValueError('TaskMetadata64bit ABI')
    offset,high=struct.unpack('<iI',payload);request,kv,merge=struct.unpack('<hHi',payload)
    if high or not 0<=offset<virtual_grid or not 1<=virtual_grid<=512:raise ValueError('Invalid/poison nativeCTA metadata')
    return dict(task_offset=offset,request_id=request,kv_idx=kv,merge_task_offset=merge)
def expected_bindings(plan):
    return {task['virtual_CTA']:dict(metadata=fields(word(task['virtual_CTA'],task['virtual_grid']),task['virtual_grid']),output_rows=task['output_rows']) for task in plan['tasks']}

def pack_host_variant(virtual_CTA,actual_variant):
    if type(virtual_CTA)is not int or type(actual_variant)is not int or not 0<=virtual_CTA<512 or not 0<=actual_variant<65536:raise ValueError('Original CTA9/sharedvariant16 range')
    return 0x40000000 | (virtual_CTA<<16) | actual_variant

def unpack_host_variant(packed,registered_variants):
    if type(packed)is not int or not 0<=packed<2**31 or packed&0xfe000000!=0x40000000:raise ValueError('Missing tagged native host variant')
    cta=(packed>>16)&0x1ff;variant=packed&0xffff
    if not 0<=variant<registered_variants:raise ValueError('Invalid registered native code variant')
    return cta,variant
