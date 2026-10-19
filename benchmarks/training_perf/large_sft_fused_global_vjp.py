"""Three-pass global VJP experiment with native forward and qualified local VJP.

The deterministic global extension widens feature tiles to512, uses eight
query siblings per KV head, and visits all causal keys. Qualification is separate.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

try:
    from . import large_sft_fused_local_vjp as local
except ImportError:
    import large_sft_fused_local_vjp as local

LENGTHS=local.LENGTHS
M,N=16,16


def source():
    value=local.SOURCE
    replacements=(('256','512'),('head//2','head//8'),('range(2)','range(8)'),
        ('head=kv*2+sibling','head=kv*8+sibling'),
        ('first=(tl.maximum(0,block*M-1023)//N)*N','first=0'),
        ('&(keys[None,:]>rows[:,None]-1024)',''),
        ('limit=tl.minimum(T,block*N+N+1023)','limit=T'))
    for before,after in replacements:
        assert before in value
        value=value.replace(before,after)
    return value


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    value=source();filename=str(Path(__file__).resolve())+':global_vjp'
    linecache.cache[filename]=(len(value),None,value.splitlines(True),filename)
    module=ModuleType('global_vjp_kernel');module.__file__=filename
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(value,filename,'exec'),module.__dict__)
    return module._statistics,module._query,module._key_value


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit fused global-VJP experiment admission required')
    core=local.create(torch,enabled=True);original=core.vjp
    def vjp(q,k,v,go,window):
        if window is not None:return original(q,k,v,go,window)
        length,dimension,groups=core.validate(q,k,v,go,window=window)
        assert dimension==512 and groups==8 and q.stride(-1)==k.stride(-1)==v.stride(-1)==go.stride(-1)==1
        assert k.stride()==v.stride()
        stats=[torch.empty((32,length),device=q.device,dtype=torch.float32) for _ in range(3)]
        dq=torch.empty(q.shape,device=q.device,dtype=q.dtype)
        dk=torch.empty(k.shape,device=k.device,dtype=k.dtype);dv=torch.empty_like(dk)
        common=(q,k,v,go,*stats)
        strides=(q.stride(1),q.stride(2),k.stride(1),k.stride(2),go.stride(2),go.stride(1))
        first,second,third=kernels()
        options=dict(M=M,N=N,num_warps=8,num_stages=1,enable_fp_fusion=False,enable_reflect_ftz=False)
        with torch.no_grad():
            first[((length+M-1)//M,32)](*common,length,*strides,**options)
            second[((length+M-1)//M,32)](*common,dq,length,*strides,**options)
            third[((length+N-1)//N,4)](*common,dk,dv,length,*strides,**options)
        return dq,dk,dv
    core.vjp=vjp
    return core

LICENSE_NOTICE=local.LICENSE_NOTICE
PRIMARY_SOURCE=local.PRIMARY_SOURCE
