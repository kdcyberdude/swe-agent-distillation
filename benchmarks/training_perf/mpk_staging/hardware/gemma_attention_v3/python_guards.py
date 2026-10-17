def _gemma4_byte_span(self, tensor):
    if tensor.dtype not in (bfloat16,int64):
        raise ValueError('Gemma4 memory-span dtype')
    width=2 if tensor.dtype==bfloat16 else 8
    if len(tensor.shape)<1 or len(tensor.shape)!=len(tensor.stride):
        raise ValueError('Gemma4 memory-span rank')
    offset=tensor.view_offset
    root=tensor.base_guid or tensor.guid
    if not isinstance(root,int) or root<=0 or not isinstance(offset,int) or offset<0 or offset%width or (not tensor.base_guid and offset):
        raise ValueError('Gemma4 memory-span storage metadata')
    count=1
    for size,stride in zip(tensor.shape,tensor.stride):
        if type(size) is not int or size<1 or type(stride) is not int or stride<1:
            raise ValueError('Gemma4 memory-span dimensions/strides')
        count+=(size-1)*stride
    end=offset+count*width
    if end>2**63-1:
        raise ValueError('Gemma4 memory-span overflow')
    return root,offset,end

def _gemma4_disjoint(self, a, b):
    ar,ab,ae=self._gemma4_byte_span(a)
    br,bb,be=self._gemma4_byte_span(b)
    if ar==br and ab<be and bb<ae:
        raise ValueError('Gemma4 overlapping tensor views')
