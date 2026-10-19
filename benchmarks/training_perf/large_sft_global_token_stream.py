"""Global token-range scheduling with unchanged native query256 contractions.

Keep normalized prefix K/V and FP32 dK/dV until their query dependencies have
completed. Forward never reads unpublished future K/V (initialized to NaN).
Operation experiment only; no distributed/model/performance admission.
"""
from pathlib import Path


class Cursor:
    def __init__(self,total,backward=False):
        self.total,self.backward=total,backward
        self.position=total if backward else 0
        self.active=None;self.failed=False;self.calls=0

    def begin(self,start,end):
        assert not self.failed and self.active is None
        assert 0<=start<end<=self.total and start%256==0 and (end%256==0 or end==self.total)
        assert (end if self.backward else start)==self.position, 'Exact contiguous token-range visitation'
        self.active=start,end

    def complete(self):
        assert self.active is not None and not self.failed
        self.position=self.active[0 if self.backward else 1]
        self.active=None;self.calls+=1

    def finish(self):
        assert not self.failed and self.active is None and self.position==(0 if self.backward else self.total)


def transform(original):
    seams=[
        ('def _compute(torch, q, k, v, window, incoming=None, ledger=None, packing_ledger=None):',
         'def _compute(torch, q, k, v, window, incoming=None, ledger=None, packing_ledger=None, *, _state, _start, _end):'),
        ('    total, dim = q.shape[2:]','    assert window is None\n    total, dim = k.shape[2:]'),
        ('        dk = torch.zeros_like(k, dtype=torch.bfloat16 if streaming else torch.float32)\n'
         '        dv = torch.zeros_like(v, dtype=torch.bfloat16 if streaming else torch.float32)',
         '        dk, dv = _state'),
        ('        out = torch.empty((1, total, q.shape[1], dim), device=q.device, dtype=q.dtype)',
         '        out = torch.empty((1, q.shape[2], q.shape[1], dim), device=q.device, dtype=q.dtype)'),
        ('    for start, end, key_start in blocks(total, window, reverse=backward):',
         '    for start, end, key_start in blocks(total, window, reverse=backward):\n'
         '        if start < _start or end > _end:continue'),
        ('gq = q[0, hfirst:hlast, start:end]','gq = q[0, hfirst:hlast, start-_start:end-_start]'),
        ('incoming[0, start:end, hfirst:hlast]','incoming[0, start-_start:end-_start, hfirst:hlast]'),
        ('out[0, start:end, hfirst:hlast]','out[0, start-_start:end-_start, hfirst:hlast]'),
        ('dq[0, hfirst:hlast, start:end]','dq[0, hfirst:hlast, start-_start:end-_start]'),
        ('        return dq, dk if streaming else dk.to(k.dtype), dv if streaming else dv.to(v.dtype)',
         '        return dq, dk[:,:,_start:_end].to(k.dtype), dv[:,:,_start:_end].to(v.dtype)'),
    ]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,(before,changed.count(before))
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    assert inverse==original, 'All native GEMMs, masks, pack/delta formulas and head/query reduction order preserved'
    return changed


def compile_step(source,namespace):
    scope=dict(namespace)
    exec(compile(transform(source),str(Path(__file__).resolve())+':query_range_inverse','exec'),scope)
    return scope['_compute']


class Frame:
    def __init__(self,torch,total,device,forward,backward):
        self.torch,self.total,self.device=torch,total,device
        self.forward_operation,self.backward_operation=forward,backward
        shape=(1,4,total,512)
        self.k=torch.full(shape,float('nan'),device=device,dtype=torch.bfloat16)
        self.v=torch.full_like(self.k,float('nan'))
        self.forward_cursor=Cursor(total);self.backward_cursor=None
        self.pending=None

    def forward(self,q,k,v,start):
        end=start+q.shape[2];self.forward_cursor.begin(start,end)
        assert tuple(q.shape)==(1,32,end-start,512)
        assert tuple(k.shape)==tuple(v.shape)==(1,4,end-start,512)
        try:
            self.k[:,:,start:end].copy_(k);self.v[:,:,start:end].copy_(v)
            result=self.forward_operation(self.torch,q,self.k,self.v,None,
                _state=None,_start=start,_end=end)
            self.forward_cursor.complete()
            return result
        except BaseException:
            self.forward_cursor.failed=True
            raise

    def begin_backward(self):
        self.forward_cursor.finish()
        if self.backward_cursor is not None:self.backward_cursor.finish()
        self.backward_cursor=Cursor(self.total,True)
        self.pending=(self.torch.zeros_like(self.k,dtype=self.torch.float32),
            self.torch.zeros_like(self.v,dtype=self.torch.float32))

    def backward(self,q,incoming,start):
        end=start+q.shape[2];self.backward_cursor.begin(start,end)
        assert tuple(incoming.shape)==(1,end-start,32,512)
        try:
            result=self.backward_operation(self.torch,q,self.k,self.v,None,incoming,
                _state=self.pending,_start=start,_end=end)
            self.backward_cursor.complete()
            return result
        except BaseException:
            self.backward_cursor.failed=True
            raise
