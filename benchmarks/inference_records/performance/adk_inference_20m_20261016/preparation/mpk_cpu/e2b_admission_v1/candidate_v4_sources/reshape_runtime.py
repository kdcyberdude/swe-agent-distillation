"""Model-side metadata reshape using genuine MPK views, preserving contiguity.

Pinned view.cc:set_view_strides inherits parent strides for SAME rank even when
Graph::view changes row/column dimensions. A two-hop rank-changing view avoids
that bug for a proven contiguous input; no copies, precision changes or kernels.
"""
import math

class ReshapeRuntime:
    def __init__(self,runtime):self.runtime=runtime;self.fixups=[]
    def __getattr__(self,name):return getattr(self.runtime,name)
    def view(self,input,new_shape):
        new_shape=tuple(new_shape)
        if len(new_shape)==input.num_dims and new_shape!=input.shape:
            stride=1
            for d,s in zip(reversed(input.shape),reversed(input.stride)):
                if s!=stride:raise ValueError('refuse flattening a noncontiguous model view')
                stride*=d
            n=math.prod(input.shape)
            if n!=math.prod(new_shape):raise ValueError('reshape changes element count')
            flat=self.runtime.view(input,(n,))
            out=self.runtime.view(flat,new_shape)
            self.fixups.append({'input_shape':input.shape,'input_stride':input.stride,
                                'output_shape':out.shape,'output_stride':out.stride})
            return out
        return self.runtime.view(input,new_shape)
