"""Token scheduling of the current M16/N32 local attention operations.

Keep full normalized K/V and full FP32 statistics. A two-block Q/dO ring
retains the future queries needed by each current key block in reverse.
Only addressing and launch ranges change; all reduction bodies are retained.
This is an operation experiment, without model/performance qualification.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

try:
    from . import large_sft_fused_local_vjp as native
    from . import large_sft_local_launch_tuned as current
    from .large_sft_global_token_stream import Cursor
except ImportError:
    import large_sft_fused_local_vjp as native
    import large_sft_local_launch_tuned as current
    from large_sft_global_token_stream import Cursor


def replace(source,seams):
    changed=source
    for before,after,count in seams:
        assert changed.count(before)==count,(before,changed.count(before),count)
        changed=changed.replace(before,after)
    inverse=changed
    for before,after,_ in reversed(seams):inverse=inverse.replace(after,before)
    assert inverse==source,'All contraction and reduction expressions preserved'
    return changed


def backward_source():
    return replace(native.SOURCE,[
        ('M:tl.constexpr,N:tl.constexpr):','M:tl.constexpr,N:tl.constexpr,B:tl.constexpr,RING:tl.constexpr,WIDTH:tl.constexpr):',3),
        ('block=tl.program_id(0);head=tl.program_id(1)','block=tl.program_id(0)+B//M;head=tl.program_id(1)',2),
        ('block=tl.program_id(0);kv=tl.program_id(1)','block=tl.program_id(0)+B//N;kv=tl.program_id(1)',1),
        ('Q+head*QH+rows[:,None]*QT','Q+head*QH+(rows%RING)[:,None]*QT',3),
        ('GO+head*GH+rows[:,None]*GT','GO+head*GH+(rows%RING)[:,None]*GT',3),
        ('DQ+head*T*256+rows[:,None]*256','DQ+head*WIDTH*256+(rows-B)[:,None]*256',1),
        ('DK+kv*T*256+keys[:,None]*256','DK+kv*WIDTH*256+(keys-B)[:,None]*256',1),
        ('DV+kv*T*256+keys[:,None]*256','DV+kv*WIDTH*256+(keys-B)[:,None]*256',1),
    ])


def forward_source():
    return replace(current.forward.source(),[
        ('def _compute(torch, q, k, v, window, incoming=None, ledger=None, packing_ledger=None):',
         'def _compute(torch, q, k, v, window, incoming=None, ledger=None, packing_ledger=None, *, _start, _end):',1),
        ('    total, dim = q.shape[2:]','    assert window == 1024 and incoming is None\n    total, dim = k.shape[2:]',1),
        ('        out = torch.empty((1, total, q.shape[1], dim), device=q.device, dtype=q.dtype)',
         '        out = torch.empty((1, q.shape[2], q.shape[1], dim), device=q.device, dtype=q.dtype)',1),
        ('    for start, end, key_start in blocks(total, window, reverse=backward):',
         '    for start, end, key_start in blocks(total, window, reverse=backward):\n'
         '        if start < _start or end > _end:continue',1),
        ('gq = q[0, hfirst:hlast, start:end]','gq = q[0, hfirst:hlast, start-_start:end-_start]',1),
        ('out[0, start:end, hfirst:hlast]','out[0, start-_start:end-_start, hfirst:hlast]',1),
    ])


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    source=backward_source();filename=str(Path(__file__).resolve())+':local_token_vjp'
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    module=ModuleType('large_sft_local_token_vjp');module.__file__=filename
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(source,filename,'exec'),module.__dict__)
    return module._statistics,module._query,module._key_value


class Ring:
    def __init__(self,total):
        self.total=total;self.tags=[None]*2048
        self.cursor=Cursor(total,True)

    def publish(self,start,end):
        assert start%1024==0 and end==min(start+1024,self.total)
        self.cursor.begin(start,end)
        for token in range(start,end):self.tags[token%2048]=token
        # The original KV kernel reads the complete future local window,
        # including masked tile lanes, which cannot overwrite a live query.
        for token in range(start,min(self.total,end+1024)):
            assert self.tags[token%2048]==token,'A required current/future query was overwritten'
        return start%2048


class Frame:
    def __init__(self,torch,total,device,forward):
        self.torch,self.total,self.device=torch,total,device
        self.forward_operation=forward
        self.k=torch.full((1,16,total,256),float('nan'),device=device,dtype=torch.bfloat16)
        self.v=torch.full_like(self.k,float('nan'))
        self.forward_cursor=Cursor(total);self.ring=None

    def forward(self,q,k,v,start):
        end=start+q.shape[2]
        assert start%1024==0 and end==min(start+1024,self.total)
        self.forward_cursor.begin(start,end)
        try:
            self.k[:,:,start:end].copy_(k);self.v[:,:,start:end].copy_(v)
            result=self.forward_operation(self.torch,q,self.k,self.v,1024,_start=start,_end=end)
            self.forward_cursor.complete()
            return result
        except BaseException:
            self.forward_cursor.failed=True
            raise

    def begin_backward(self):
        self.forward_cursor.finish()
        if self.ring is not None:self.ring.cursor.finish()
        self.ring=Ring(self.total)
        self.q=self.torch.full((1,32,2048,256),float('nan'),device=self.device,dtype=self.torch.bfloat16)
        self.go=self.torch.full((1,2048,32,256),float('nan'),device=self.device,dtype=self.torch.bfloat16)
        self.statistics=tuple(self.torch.full((32,self.total),float('nan'),device=self.device,
            dtype=self.torch.float32) for _ in range(3))

    def backward(self,q,incoming,start):
        end=start+q.shape[2];width=end-start
        slot=self.ring.publish(start,end)
        try:
            self.q[:,:,slot:slot+width].copy_(q);self.go[:,slot:slot+width].copy_(incoming)
            gradients=(self.torch.empty((1,32,width,256),device=self.device,dtype=q.dtype),
                self.torch.empty((1,16,width,256),device=self.device,dtype=q.dtype),
                self.torch.empty((1,16,width,256),device=self.device,dtype=q.dtype))
            common=(self.q,self.k,self.v,self.go,*self.statistics)
            strides=(self.q.stride(1),self.q.stride(2),self.k.stride(1),self.k.stride(2),self.go.stride(2),self.go.stride(1))
            launches=current.LAUNCHES[self.torch.cuda.get_device_capability()]
            for index,(operation,(warps,stages)) in enumerate(zip(kernels(),launches)):
                outputs=() if index==0 else gradients[:1] if index==1 else gradients[1:]
                tile,heads=(16,32) if index<2 else (32,16)
                operation[((width+tile-1)//tile,heads)](*common,*outputs,self.total,*strides,
                    M=16,N=32,B=start,RING=2048,WIDTH=width,num_warps=warps,num_stages=stages,
                    enable_fp_fusion=False,enable_reflect_ftz=False)
            self.ring.cursor.complete()
            return gradients
        except BaseException:
            self.ring.cursor.failed=True
            raise
