"""Exact native BF16 Mblock8 fragment layout, not a dense output matrix."""
import math,struct

def capacity(tile_n):
    if tile_n not in (64,128):raise ValueError('Native tileN64/128 required')
    return 16*tile_n

def active_indices(tile_n):
    size=capacity(tile_n);active=tile_n//2
    return tuple(index for index in range(size) if ((index//4)//active)%2==0)

def address(tile_n,slice_index,group,lane,component):
    if slice_index<0 or group not in (0,2,4,6) or not 0<=lane<tile_n//2 or component not in range(4):raise ValueError('Native fragment address')
    return slice_index*capacity(tile_n)+(group*(tile_n//2)+lane)*4+component

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def reduce_cpu(partials,tile_n,initial=None):
    """Source arithmetic/layout oracle only; no native payload or serving path."""
    size=capacity(tile_n)
    if not 1<=len(partials)<=512 or any(len(row)!=size for row in partials):raise ValueError('Complete native partial fragment rows required')
    output=list(initial) if initial is not None else [None]*size
    if len(output)!=size:raise ValueError('Native output capacity changed')
    for index in active_indices(tile_n):
        value=partials[0][index]
        if value is None or not math.isfinite(value):raise ValueError('Finite native active fragment required')
        for row in partials[1:]:
            if row[index] is None or not math.isfinite(row[index]):raise ValueError('Finite native active fragment required')
            value=f32(row[index]+value) # Native current_fragment += previousC_tmp.
        output[index]=value
    return output
