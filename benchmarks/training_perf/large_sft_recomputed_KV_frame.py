"""Single-head helper backward with locally recomputed native statistics.

Preload BF16 K/V once. Reuse the current high-only P/dS and query256 products;
derive FP32 statistics from this GPU's backward QK scores. No owner-statistic
transport, forward attention, RPC or model admission is implemented here.
"""
import types
import weakref

try:
    from . import large_sft_single_KV_frame as parent
except ImportError:
    import large_sft_single_KV_frame as parent


def native_source():
    return parent.traversal.transform(parent.parent.single_frame.transform(parent._scope['current'].source()))


def source():
    return parent.replace(native_source(),[
        ('_statistics(start,length) if fused_probability else None',
         '_statistics(p,start,length) if fused_probability else None')])


def code_identity(code):
    return (code.co_code,code.co_names,code.co_varnames,code.co_argcount,code.co_kwonlyargcount,
        tuple(code_identity(value) if isinstance(value,types.CodeType) else value for value in code.co_consts))


class _Carrier:
    def __init__(self,torch,total,device,forward,backward):self.backward_operation=backward


def bind(torch,total,device,index):
    assert index in (41,47)
    assert device.type=='cuda' and device.index in range(6) and torch.cuda.current_device()==device.index
    namespace={**parent._provider.__globals__,
        'attention':types.SimpleNamespace(**{**vars(parent.traversal),'Frame':_Carrier})}
    factory=types.FunctionType(parent._provider.__code__,namespace,'provider')
    _,carrier=factory(types.SimpleNamespace(index=index,mode='candidate'),torch,total,device)
    original=carrier.backward_operation
    check=dict(original.__globals__);exec(compile(native_source(),__file__+':native_step_identity','exec'),check)
    assert code_identity(check['_compute'].__code__)==code_identity(original.__code__),'Current native step changed'
    current=parent._scope['current'];artifacts=current.forward.ARTIFACTS
    backend=current.exporter.bind(torch,str(artifacts/'research_sources/SoftMax.cu'),
        str(artifacts/'research_sources/pytorch-LICENSE'),str(artifacts/'native_softmax_stats_build_v1'))
    report=dict(recomputed_queries=0,native_query_tile=256,forward_attention_calls=0,
        statistics_transferred_from_owner=False)
    def statistics(logits,start,length):
        assert parent.ownership.admitted(start,length)
        high,low,debug,values=backend.pack(logits,start,length,False)
        assert debug.numel()==0 and values.dtype==torch.float32 and tuple(values.shape)==(8*length,2)
        # Dispose of unused probability planes before dP/high-PDS allocations.
        del high,low,debug
        report['recomputed_queries']+=1
        return values
    scope={**original.__globals__,'_statistics':statistics}
    exec(compile(source(),__file__+':same_products_local_native_statistics','exec'),scope)
    return types.SimpleNamespace(operation=scope['_compute'],report=report)


class Frame(parent.Frame):
    def __init__(self,torch,total,device,*,index):
        assert type(total) is int and 12288<=total<=32768
        assert device.type=='cuda' and device.index in range(6) and torch.cuda.current_device()==device.index
        self.bound=bind(torch,total,device,index)
        super().__init__(torch,total,device,None,self.bound.operation)
        self.stream=torch.cuda.current_stream(device).cuda_stream;self.closed=False

    def check_stream(self):
        assert not self.closed and self.torch.cuda.current_device()==self.device.index
        assert self.torch.cuda.current_stream(self.device).cuda_stream==self.stream

    def forward(self,*args):raise AssertionError('Helper preloads K/V and performs no forward attention')

    def preload(self,k,v,start):
        self.check_stream();assert self.backward_cursor is None
        assert k.dtype==v.dtype==self.torch.bfloat16 and k.device==v.device==self.device
        assert k.is_contiguous() and v.is_contiguous()
        end=start+k.shape[2]
        assert tuple(k.shape)==tuple(v.shape)==(1,1,end-start,512)
        self.forward_cursor.begin(start,end)
        try:
            self.k[:,:,start:end].copy_(k);self.v[:,:,start:end].copy_(v)
            self.forward_cursor.complete()
        except BaseException:self.forward_cursor.failed=True;raise

    def begin_backward(self):
        assert not self.closed and self.backward_cursor is None,'One backward per preloaded document'
        self.check_stream();super().begin_backward()

    def backward(self,q,incoming,start):
        self.check_stream()
        assert q.dtype==incoming.dtype==self.torch.bfloat16 and q.device==incoming.device==self.device
        return super().backward(q,incoming,start)

    def finish(self):
        self.check_stream();self.forward_cursor.finish();self.backward_cursor.finish()
        assert self.bound.report['recomputed_queries']==parent.ownership.planes(self.total)
        references=[weakref.ref(value) for value in (self.k,self.v,*self.pending)]
        self.k=self.v=self.pending=None
        assert all(reference() is None for reference in references),'Helper tensor escaped its frame'
        self.closed=True
        # Global allocator deltas race with the native training thread. New
        # helper buffers use ownership/stream checks; native release guards
        # remain intact and need a shared allocation lock in a future RPC.
        return {**self.bound.report,'all_owned_tensor_objects_released':True,
            'allocation_stream_unchanged':True,'global_allocator_delta_used':False}
