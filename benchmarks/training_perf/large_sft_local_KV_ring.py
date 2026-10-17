"""Two-block native local K/V addressing, with explicit backward restoration.

Only tensor addresses change in the original M16/N32 VJP. Forward gathers the
same represented key range before the same native contractions. The caller
must restore current/previous K/V before backward; this operation module does
not yet implement decoder lookahead or claim a full-stage memory reduction.
"""
from functools import lru_cache
import linecache
from pathlib import Path
from types import FunctionType,ModuleType

try:
    from . import large_sft_local_token_stream as parent
except ImportError:
    import large_sft_local_token_stream as parent


class Tags:
    def __init__(self,total):self.total=total;self.values=[None]*2048

    def publish(self,start,end):
        assert start%1024==0 and end==min(self.total,start+1024)
        for token in range(start,end):self.values[token%2048]=token

    def require(self,start,end):
        assert 0<=start<end<=self.total and end-start<=2048
        assert all(self.values[token%2048]==token for token in range(start,end)),'Required K/V block was overwritten'


def forward_source():
    return parent.replace(parent.forward_source(),[
        ('*, _start, _end):','*, _start, _end, _total, _base):',1),
        ('    total, dim = k.shape[2:]','    total, dim = _total, k.shape[-1]',1),
        ('gk = k[0, first:last, key_start:end]','gk = k[0, first:last, key_start-_base:end-_base]',1),
        ('gv = v[0, first:last, key_start:end]','gv = v[0, first:last, key_start-_base:end-_base]',1),
    ])


def backward_source():
    source=parent.backward_source()
    before='keys[None,:]*KT';after='(keys[None,:]%RING)*KT'
    assert source.count(before)==6
    changed=source.replace(before,after)
    assert changed.replace(after,before)==source
    return changed


@lru_cache(maxsize=1)
def kernels():
    import triton
    import triton.language as tl
    assert triton.__version__=='3.7.1'
    source=backward_source();filename=str(Path(__file__).resolve())+':local_KV_ring'
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    module=ModuleType('large_sft_local_KV_ring');module.__file__=filename
    module.__dict__.update(triton=triton,tl=tl)
    exec(compile(source,filename,'exec'),module.__dict__)
    return module._statistics,module._query,module._key_value


class Frame(parent.Frame):
    def __init__(self,torch,total,device,forward):
        self.torch,self.total,self.device=torch,total,device
        self.forward_operation=forward
        self.k=torch.full((1,16,2048,256),float('nan'),device=device,dtype=torch.bfloat16)
        self.v=torch.full_like(self.k,float('nan'))
        self.forward_cursor=parent.Cursor(total);self.ring=None;self.tags=Tags(total)
        self.versions=self.k._version,self.v._version

    def publish(self,k,v,start):
        assert self.versions==(self.k._version,self.v._version),'External K/V storage mutation'
        end=start+k.shape[2]
        assert k.shape==v.shape and tuple(k.shape)==(1,16,end-start,256)
        self.tags.publish(start,end);slot=start%2048
        self.k[:,:,slot:slot+end-start].copy_(k);self.v[:,:,slot:slot+end-start].copy_(v)
        self.versions=self.k._version,self.v._version

    def window(self,start,end):
        self.tags.require(start,end)
        parts=[(first,min(end,first+1024)) for first in range(start,end,1024)]
        def gather(tensor):
            return self.torch.cat([tensor[:,:,first%2048:first%2048+last-first] for first,last in parts],dim=2)
        return gather(self.k),gather(self.v)

    def forward(self,q,k,v,start):
        end=start+q.shape[2];self.forward_cursor.begin(start,end)
        try:
            self.publish(k,v,start);base=max(0,start-1024)
            keys,values=self.window(base,end)
            result=self.forward_operation(self.torch,q,keys,values,1024,
                _start=start,_end=end,_total=self.total,_base=base)
            self.forward_cursor.complete();return result
        except BaseException:
            self.forward_cursor.failed=True;raise

    def restore(self,k,v,start):
        # Operation fixtures supply represented K/V here. A decoder must
        # prepare these values without retaining full32K GPU K/V tensors.
        for first in range(max(0,start-1024),min(self.total,start+1024),1024):
            self.publish(k[:,:,first:min(self.total,first+1024)],v[:,:,first:min(self.total,first+1024)],first)

    _backward=FunctionType(parent.Frame.backward.__code__,{**vars(parent),'kernels':kernels},'_backward')

    def backward(self,q,incoming,start):
        assert self.versions==(self.k._version,self.v._version)
        self.tags.require(max(0,start-1024),start+q.shape[2])
        return self._backward(q,incoming,start)
