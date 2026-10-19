"""Two independent KV0 streams shared by training stages GPU4 and GPU0.

GPU0 serves layers47/41 before its normal backward receive. Original stage
bindings and full source QKV/LoRA autograd remain; only frame backward changes.
"""
from datetime import timedelta

try:
    from . import large_sft_cached31_service_profile as parent
    from . import large_sft_KV_peer_service as peer
except ImportError:
    import large_sft_cached31_service_profile as parent
    import large_sft_KV_peer_service as peer

CONTEXT=None


class Link:
    def __init__(self,dist,group):self.dist,self.group=dist,group
    def send(self,value,dst):return self.dist.send(value,dst=(4,0)[dst],group=self.group)
    def recv(self,value,src):return self.dist.recv(value,src=(4,0)[src],group=self.group)


class Server:
    def __init__(self,torch,link,nonce,device,operation):
        self.torch,self.link,self.nonce,self.device,self.operation=torch,link,nonce,device,operation
        self.states={}

    def initialize(self,total,visit):
        assert not self.states
        for layer in (41,47):
            header=self.torch.empty(8,device=self.device,dtype=self.torch.int64);self.link.recv(header,src=0)
            case=visit*60+layer
            assert header.tolist()==[1,self.nonce,case,total,layer,0,0,0]
            shape=(1,1,total,512)
            k,v=(self.torch.empty(shape,device=self.device,dtype=self.torch.bfloat16) for _ in range(2))
            for value in (k,v):self.link.recv(value,src=0)
            pending=tuple(self.torch.zeros(shape,device=self.device,dtype=self.torch.float32) for _ in range(2))
            self.states[layer]=dict(k=k,v=v,pending=pending,case=case,total=total,layer=layer,
                verify=False,zero=False,position=total,calls=0,input_digest=None,gradient_digest=None)

    def block(self,start,end):
        for layer in (47,41):
            row=self.states[layer];assert row['position']==end
            header=self.torch.empty(8,device=self.device,dtype=self.torch.int64);self.link.recv(header,src=0)
            assert header.tolist()==[2,self.nonce,row['case'],start,end,0,0,0]
            q=self.torch.empty((1,8,end-start,512),device=self.device,dtype=self.torch.bfloat16)
            incoming=self.torch.empty((1,end-start,8,512),device=self.device,dtype=self.torch.bfloat16)
            for value in (q,incoming):self.link.recv(value,src=0)
            result=self.operation(self.torch,q,row['k'],row['v'],None,incoming,
                _state=row['pending'],_start=start,_end=end)
            for value in result:self.link.send(value.contiguous(),dst=0)
            row['position']=start;row['calls']+=1

    def finish(self):
        rows=[]
        for layer in (41,47):
            state=self.states[layer]
            assert state['position']==0 and state['calls']==(state['total']+1023)//1024
            rows.append({key:value for key,value in state.items() if key not in ('k','v','pending')})
        self.states.clear();return rows


def initialize(torch,dist,rank,plan):
    global CONTEXT
    assert CONTEXT is None
    group=dist.new_group(ranks=[0,4],timeout=timedelta(seconds=120))
    CONTEXT=dict(torch=torch,dist=dist,rank=rank,group=group,nonce=plan['KV_peer_service_nonce'])
    if rank in (0,4):CONTEXT['link']=Link(dist,group)


def close(rank,execution):
    global CONTEXT
    assert CONTEXT['rank']==rank
    if rank==4:assert all(client.active is None and client.pending is None for client in execution.clients.values())
    if rank==0:assert not execution.server.states
    if rank in (0,4):
        CONTEXT['dist'].barrier(group=CONTEXT['group'])
        CONTEXT['dist'].destroy_process_group(CONTEXT['group'])
    CONTEXT=None


class Stage(parent.Stage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.peer_rank=self.torch.cuda.current_device();assert CONTEXT['rank']==self.peer_rank
        self.clients={};self.server=None
        if self.peer_rank==0:
            self.server=Server(self.torch,CONTEXT['link'],CONTEXT['nonce'],
                self.torch.device('cuda',0),peer.fallback(self.torch))
        self.replace_source_frames()

    def replace_source_frames(self):
        if self.peer_rank!=4:return
        assert [layer.index for layer in self.layers if layer.index%6==5]==[41,47]
        for layer in self.layers:
            if layer.index%6!=5:continue
            if layer.index not in self.clients:
                self.clients[layer.index]=peer.Source(self.torch,CONTEXT['link'],CONTEXT['nonce'],self.torch.device('cuda',4))
            client=self.clients[layer.index];assert client.active is None and client.pending is None
            # Native Stream/Control closures dispatch through the layer's
            # current frame/core, as the original reset does. Cache objects,
            # parameters, projection bindings and tensor shapes stay owned.
            layer.core,layer.frame=peer.provider(client)(layer,self.torch,layer.total,layer.values.device)

    def reset(self,*args):
        result=super().reset(*args);self.replace_source_frames();return result

    def begin_backward(self):
        super().begin_backward()
        if self.peer_rank==4:
            for layer in self.layers:
                if layer.index in self.clients:
                    self.clients[layer.index].begin(layer.frame,self.profile_visit*60+layer.index,layer.index,False)
        if self.peer_rank==0:self.server.initialize(self.layers[0].total,self.profile_visit)

    def before_backward_receive(self,start,end):
        if self.peer_rank==0:self.server.block(start,end)

    def finish(self):
        result=super().finish();rows=[]
        if self.peer_rank==4:
            for index in (41,47):
                self.clients[index].complete();rows.append(self.clients[index].records[-1])
        if self.peer_rank==0:rows=self.server.finish()
        return {**result,'KV_peer_service':rows}
