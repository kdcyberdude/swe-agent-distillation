"""Dedicated KV0 service; source queues KV1..3 before receiving responses.

The helper owns one normalized prefix and FP32 dK/dV accumulation per request.
No model/optimizer objects cross this protocol. CPU byte digests are enabled
for correctness proofs and disabled for separately identified warm timings.
"""
import hashlib
try:
    from . import large_sft_partitioned_global_frame as partition
except ImportError:
    import large_sft_partitioned_global_frame as partition


def update_digest(torch,digest,values):
    for value in values:digest.update(value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def fallback(torch):
    original=partition.parent.global_layer
    core=original.current.backward.packing.parent.packed.create(torch,enabled=True)
    operation,_,_=original.current.backward.compute(torch,core)
    return original.attention.compile_step(original.current.backward.source(),operation.__globals__)


class Source:
    def __init__(self,torch,dist,nonce,device):
        self.torch,self.dist,self.nonce,self.device=torch,dist,nonce,device
        self.records=[];self.active=None;self.pending=None

    def header(self,values):
        value=self.torch.tensor(values,device=self.device,dtype=self.torch.int64)
        self.dist.send(value,dst=1)

    def begin(self,frame,case,layer,verify,zero=False):
        assert self.active is None and self.pending is None
        self.header([1,self.nonce,case,frame.total,layer,int(verify),int(zero),0])
        for value in (frame.k[:,:1].contiguous(),frame.v[:,:1].contiguous()):self.dist.send(value,dst=1)
        self.active=dict(case=case,total=frame.total,layer=layer,verify=verify,zero=zero,
            position=frame.total,calls=0,input_digest=hashlib.sha256(),gradient_digest=hashlib.sha256())

    def start(self,q,incoming,start,end):
        row=self.active;assert row is not None and self.pending is None and end==row['position']
        values=(q.contiguous(),incoming.contiguous())
        if row['verify']:update_digest(self.torch,row['input_digest'],values)
        self.header([2,self.nonce,row['case'],start,end,0,0,0])
        # Complete these short sends before source compute. Responses are not
        # posted until after local work, avoiding a receive kernel waiting on
        # helper computation alongside the source's matrix multiplications.
        for value in values:self.dist.send(value,dst=1)
        self.pending=(start,end)

    def finish(self):
        row=self.active;assert row is not None and self.pending is not None
        start,end=self.pending;length=end-start
        values=tuple(self.torch.empty(shape,device=self.device,dtype=self.torch.bfloat16) for shape in
            [(1,8,length,512),(1,1,length,512),(1,1,length,512)])
        for value in values:self.dist.recv(value,src=1)
        if row['verify']:update_digest(self.torch,row['gradient_digest'],values)
        row['position']=start;row['calls']+=1;self.pending=None
        return values

    def complete(self):
        row=self.active;assert row is not None and row['position']==0 and row['calls']==32 and self.pending is None
        result={k:v for k,v in row.items() if not k.endswith('_digest')}
        for key in ('input_digest','gradient_digest'):result[key]=row[key].hexdigest() if row['verify'] else None
        self.records.append(result);self.active=None

    def stop(self):
        assert self.active is None and self.pending is None
        self.header([0,self.nonce,0,0,0,0,0,0])


def async_split(torch,local,service):
    ledger=dict(calls=0,tokens=0,helper_KV_heads=1,local_KV_heads=3,query_heads_per_KV=8)
    def operation(torch,q,k,v,window,incoming=None,*,_state,_start,_end):
        assert window is None and incoming is not None and q.shape[1]==32 and k.shape[1]==4
        service.start(q[:,:8],incoming[:,:,:8],_start,_end)
        own=local(torch,q[:,8:],k[:,1:],v[:,1:],None,incoming[:,:,8:],
            _state=tuple(value[:,1:] for value in _state),_start=_start,_end=_end)
        remote=service.finish()
        ledger['calls']+=1;ledger['tokens']+=_end-_start
        return tuple(torch.cat((a,b),dim=1) for a,b in zip(remote,own))
    operation.ledger=ledger
    return operation


def provider(service):
    def split(torch,local,unused_fallback):return async_split(torch,local,service)
    namespace={**partition._scope,'_partition_step':split}
    exec(compile(partition.source(),__file__+':same_partition_with_peer_request','exec'),namespace)
    return namespace['provider']


def serve(torch,dist,nonce,device,lengths):
    operation=fallback(torch);records=[]
    while True:
        header=torch.empty(8,device=device,dtype=torch.int64);dist.recv(header,src=0)
        fields=header.tolist();assert fields[1]==nonce
        if fields[0]==0:
            assert fields==[0,nonce,0,0,0,0,0,0]
            break
        kind,_,case,total,layer,verify,zero,reserved=fields
        assert kind==1 and total in lengths and layer==59 and verify in (0,1) and zero in (0,1) and reserved==0
        shape=(1,1,total,512)
        k,v=(torch.empty(shape,device=device,dtype=torch.bfloat16) for _ in range(2))
        for value in (k,v):dist.recv(value,src=0)
        pending=tuple(torch.zeros(shape,device=device,dtype=torch.float32) for _ in range(2))
        inputs,gradients=hashlib.sha256(),hashlib.sha256();calls=0
        blocks=[(start,min(start+1024,total)) for start in range(0,total,1024)]
        for start,end in reversed(blocks):
            dist.recv(header,src=0);assert header.tolist()==[2,nonce,case,start,end,0,0,0]
            q=torch.empty((1,8,end-start,512),device=device,dtype=torch.bfloat16)
            incoming=torch.empty((1,end-start,8,512),device=device,dtype=torch.bfloat16)
            for value in (q,incoming):dist.recv(value,src=0)
            if verify:update_digest(torch,inputs,(q,incoming))
            result=operation(torch,q,k,v,None,incoming,_state=pending,_start=start,_end=end)
            if verify:update_digest(torch,gradients,result)
            for value in result:dist.send(value.contiguous(),dst=0)
            calls+=1
        assert calls==32
        records.append(dict(case=case,total=total,layer=layer,verify=bool(verify),zero=bool(zero),position=0,calls=calls,
            input_digest=inputs.hexdigest() if verify else None,gradient_digest=gradients.hexdigest() if verify else None))
    return records
