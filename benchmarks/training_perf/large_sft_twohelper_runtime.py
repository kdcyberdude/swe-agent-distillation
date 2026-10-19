"""GPU4 attention-head sharing within the unchanged host-relay packet program.

Only heads0/1 of globals41/47 move to independent GPU1/5 servers. All original
forward work, four-head owner FP32 allocation/release, static KV ownership and
document-weighted optimizer work remain. This requires actual model admission.
"""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
import weakref

try:
    from . import large_sft_attention_helper_doc_wire as wire
    from . import large_sft_shared_mixed_stage as mixed
except ImportError:
    import large_sft_attention_helper_doc_wire as wire
    import large_sft_shared_mixed_stage as mixed

static=mixed.global_stage.attention
single=wire.frame.parent
CURRENT=None


class Client(wire.Client):
    def __init__(self,*args):
        super().__init__(*args)
        # Main-stream ownership avoids transient cross-stream reply frees
        # racing the original requested-byte release guards. Producer events
        # precede reuse; each prior reply has already been consumed on main.
        self.reply_stream=self.torch.cuda.current_stream(self.device)
        self.reply_buffers=[self.torch.empty(10*2**20,dtype=self.torch.uint8,device=self.device) for _ in range(2)]

    submit=wire.method(wire.parent.Client.submit,[
        ('    ready=self.torch.cuda.Event();ready.record(self.torch.cuda.current_stream(self.device))',
         '    assert self.torch.cuda.current_stream(self.device)==self.reply_stream\n    ready=self.torch.cuda.Event();ready.record(self.reply_stream)'),
        ('    def exchange():\n','    def exchange():\n        nonlocal values\n'),
        ('        with self.lock:host,_=to_host(torch,values,self.stream,ready)',
         '        with self.lock:\n            host,_=to_host(torch,values,self.stream,ready)\n            values=()'),
        ('            storage=torch.empty(size,dtype=torch.uint8,device=self.device)',
         '            assert size<=self.reply_buffers[0].numel()\n            storage=self.reply_buffers[header[2]%2][:size]')],shapes=wire.shapes)

    def finish(self):
        assert self.torch.cuda.current_stream(self.device)==self.reply_stream
        report=super().finish()
        references=[weakref.ref(value) for value in self.reply_buffers];self.reply_buffers.clear()
        assert all(reference() is None for reference in references)
        return {**report,'fixed_reply_banks_released':True,'reply_bank_capacity_bytes':10*2**20,
            'input_references_cleared_before_network_wait':True,'reply_bank_main_stream_preserved':True}


class State(single.ownership.State):
    __init__=single.method(single.ownership.State.__init__,[
        ('assert tuple(owned_heads) in ((0,1,2,3),(1,2,3))','assert tuple(owned_heads)==(2,3)')])


def provider_source():
    return single.replace(static.high.single_frame.source(),[
        ('(0,1,2,3),32140','(2,3),32140'),
        ('self.context=stream.compute(total,4)','self.context=stream.compute(total,2)')])


def owner_provider(layer,torch,total,device):
    context=CURRENT
    assert context is not None and context.rank==4 and layer.index in (41,47)
    assert device.index==4
    high=static.high
    attention=SimpleNamespace(**{**vars(high.global_layer.attention),
        'Frame':static.frame_class(layer.alias_site,layer.alias_document)})
    current=high._scope['current']
    scope={**high._scope,'attention':attention,
        'current':SimpleNamespace(**{**vars(current),'ownership':SimpleNamespace(**{**vars(current.ownership),'State':State})})}
    exec(compile(provider_source(),__file__+':two_native_owner_heads','exec'),scope)
    _,frame=scope['provider'](layer,torch,total,device)
    original_forward=frame.forward;step=frame.backward_operation
    def forward(q,k,v,start):
        assert layer.mode!='control'
        result=original_forward(q,k,v,start)
        if start+q.shape[2]==total:context.register(layer.index,frame)
        return result
    def backward(*args,**kwargs):
        assert layer.mode!='control'
        assert len(args)==6 and set(kwargs)=={'_state','_start','_end'}
        return context.backward(layer.index,frame,step,args,kwargs)
    # Keep the exact original high-PDS backend visible to the existing native
    # four-head pending-release guard's closure inspection.
    operation=FunctionType(backward.__code__,{**backward.__globals__,'_joint':step.__globals__['_joint']},
        'backward',backward.__defaults__,backward.__closure__)
    frame.forward=forward;frame.backward_operation=operation
    return high.single.create(torch,enabled=True),frame


class Coordinator:
    def __init__(self,torch,dist):
        global CURRENT
        assert CURRENT is None
        self.torch,self.dist=torch,dist;self.rank=dist.get_rank();assert self.rank in range(6)
        self.lock=wire.allocation_lock();self.groups=wire.groups(dist);self.epoch=-1
        self.clients={};self.server=None;self.registered={};self.preloads=[];self.reports=[]
        self.in_epoch=False;self.closed=False;CURRENT=self

    def begin(self,repetition):
        assert not self.closed and not self.in_epoch and repetition==self.epoch+1
        assert not self.clients and self.server is None and not self.registered and not self.preloads
        self.epoch=repetition;self.in_epoch=True;self.forward_documents=self.backward_packets=0
        if self.rank==4:
            self.clients={helper:Client(self.torch,self.dist,self.groups[helper],helper,self.lock) for helper in wire.HEADS}
        elif self.rank in wire.HEADS:
            self.server=wire.Server(self.torch,self.dist,self.groups[self.rank],self.rank,self.lock);self.server.start()

    def register(self,index,frame):
        assert self.in_epoch and self.rank==4 and index in (41,47)
        key=frame.alias_document,index
        assert key not in self.registered and frame.forward_cursor.position==frame.total
        self.registered[key]=frame

    def flush_preloads(self):
        for request in self.preloads:
            with request.consume() as values:assert not values
        self.preloads.clear()

    def forward_complete(self,document):
        assert self.in_epoch and self.rank==4
        assert set(self.registered)=={(document,41),(document,47)}
        # Called only after every GPU operation in the original F packet was
        # queued. Blocking for two old slots cannot gate their producer.
        self.flush_preloads()
        for index in (41,47):
            frame=self.registered.pop((document,index));assert frame.alias_document==document
            for helper,client in self.clients.items():
                head=wire.HEADS[helper]
                values=(frame.k[:,head:head+1].contiguous(),frame.v[:,head:head+1].contiguous())
                self.preloads.append(client.submit(wire.PRELOAD,epoch=self.epoch,doc=document,index=index,total=frame.total,
                    start=0,end=frame.total,values=values))
        self.forward_documents+=1

    def backward(self,index,frame,step,args,kwargs):
        assert self.in_epoch and self.rank==4 and index in (41,47)
        # All extra readers of native VMM pages finish before the first B read
        # can retire a page or allow a later document to overwrite its alias.
        self.flush_preloads();assert not self.registered
        torch,q,k,v,window,incoming=args;start,end=kwargs['_start'],kwargs['_end']
        assert torch is self.torch and window is None and k is frame.k and v is frame.v
        assert tuple(q.shape)==(1,32,end-start,512) and tuple(incoming.shape)==(1,end-start,32,512)
        assert kwargs['_state'] is frame.pending and frame.alias_document in range(6)
        requests=[]
        for helper,client in self.clients.items():
            head=wire.HEADS[helper];first,last=head*8,(head+1)*8
            requests.append((head,client.submit(wire.BACKWARD,epoch=self.epoch,doc=frame.alias_document,index=index,
                total=frame.total,start=start,end=end,values=(q[:,first:last].contiguous(),incoming[:,:,first:last].contiguous()))))
        local=step(torch,q[:,16:],k[:,2:],v[:,2:],None,incoming[:,:,16:],
            _state=tuple(value[:,2:] for value in frame.pending),_start=start,_end=end)
        dq=torch.empty_like(q);dk=torch.empty((1,4,end-start,512),device=q.device,dtype=q.dtype);dv=torch.empty_like(dk)
        dq[:,16:].copy_(local[0]);dk[:,2:].copy_(local[1]);dv[:,2:].copy_(local[2]);del local
        for head,request in requests:
            with request.consume() as values:
                dq[:,head*8:(head+1)*8].copy_(values[0])
                dk[:,head:head+1].copy_(values[1]);dv[:,head:head+1].copy_(values[2])
            del values
        self.backward_packets+=1
        return dq,dk,dv

    def finish(self):
        assert self.in_epoch and not self.registered
        report=dict(epoch=self.epoch,rank=self.rank)
        if self.rank==4:
            self.flush_preloads()
            assert self.forward_documents==6 and self.backward_packets==384
            for client in self.clients.values():
                request=client.submit(wire.EOF,epoch=self.epoch,doc=0,index=41,total=32212)
                with request.consume() as values:assert not values
            report['clients']=[client.finish() for client in self.clients.values()];self.clients.clear()
        elif self.server is not None:
            report['server']=self.server.finish();self.server=None
        self.in_epoch=False;report['closed_before_original_world_collectives']=True;self.reports.append(report)
        return report

    def close(self):
        assert not self.closed and not self.in_epoch and not self.clients and self.server is None
        assert not self.preloads and not self.registered and self.epoch==2 and len(self.reports)==3
        for group in self.groups.values():
            if group!=self.dist.GroupMember.NON_GROUP_MEMBER:self.dist.destroy_process_group(group)
        self.closed=True
        return dict(all_epoch_servers_clients_and_groups_closed=True,epochs=self.reports)


@contextmanager
def binding(rank):
    global CURRENT
    assert CURRENT is None and rank in range(6)
    old_provider=static.provider;old_reset=mixed.global_stage._global.provider
    old_global=mixed.GlobalLayer.finish;old_local=mixed.retire_local_workspace
    def guarded(original):
        def call(*args,**kwargs):
            assert CURRENT is not None and CURRENT.rank==rank
            with CURRENT.lock:return original(*args,**kwargs)
        return call
    global_finish=guarded(old_global);local_finish=guarded(old_local)
    if rank==4:static.provider=mixed.global_stage._global.provider=owner_provider
    if rank in (1,4,5):mixed.GlobalLayer.finish=global_finish;mixed.retire_local_workspace=local_finish
    try:yield
    finally:
        if rank==4:
            assert static.provider is owner_provider
            assert mixed.global_stage._global.provider is owner_provider
            static.provider=old_provider;mixed.global_stage._global.provider=old_reset
        if rank in (1,4,5):
            assert mixed.GlobalLayer.finish is global_finish and mixed.retire_local_workspace is local_finish
            mixed.GlobalLayer.finish=old_global;mixed.retire_local_workspace=old_local
        if CURRENT is not None:assert CURRENT.closed
        CURRENT=None
