"""Validated offline attention ABI; no Torch/CUDA imports."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Attention:
    head_dim: int
    window: int
    query_heads: int = 8
    kv_heads: int = 1
    scale: float = 1.0
    max_context: int = 32768

    def __post_init__(self):
        if (self.head_dim,self.window) not in ((256,512),(512,0)):
            raise ValueError('original E2B head/window required')
        if (self.query_heads,self.kv_heads,self.scale,self.max_context)!=(8,1,1.0,32768):
            raise ValueError('original E2B precision/attention geometry required')

    def interval(self,position):
        if type(position) is not int or not 0<=position<32768:
            raise ValueError('position outside original combined32K context')
        return max(0,position-self.window+1) if self.window else 0,position+1

    def emit(self):
        # Each task gets a disjoint single-head Q/output pointer; global
        # contiguous owner caches and scalar int64 position remain replicated.
        return f'gemma4_mpk::decode_attention<{self.head_dim},{self.window}>(task_desc->input_ptrs[0],task_desc->input_ptrs[1],task_desc->input_ptrs[2],static_cast<int64_t const*>(task_desc->input_ptrs[3]),task_desc->output_ptrs[0],0);'

    def reference(self,q,keys,values,position):
        first,end=self.interval(position)
        if len(q)!=self.head_dim or len(keys)<end or len(values)<end:
            raise ValueError('reference input shape')
        logits=[math.fsum(a*b for a,b in zip(q,keys[t])) for t in range(first,end)]
        m=max(logits);p=[math.exp(x-m) for x in logits];z=math.fsum(p)
        return [math.fsum(p[t-first]*values[t][d] for t in range(first,end))/z for d in range(self.head_dim)]


def cache_owner(layer,layer_types,first_shared=15):
    if not 0<=layer<len(layer_types):raise ValueError('invalid layer')
    if layer<first_shared:return layer,True
    return max(i for i in range(first_shared) if layer_types[i]==layer_types[layer]),False
