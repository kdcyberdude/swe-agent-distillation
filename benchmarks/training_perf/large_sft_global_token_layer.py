"""Global sibling of the native token-layer operation experiment.

Keep original query256 contractions and persistent-PDS arithmetic. Each layer
owns a separate statistics store and one FP32 full-prefix dK/dV accumulation.
The backward context spans all reverse token blocks, including warm native
forward replay checks before each block's statistics are consumed.
"""
import inspect
import textwrap
from types import SimpleNamespace

try:
    from . import large_sft_local_token_layer as parent
    from . import large_sft_global_token_stream as attention
    from . import large_sft_score_delta_attention as current
    from . import large_sft_persistent_score_delta_run as persistent
except ImportError:
    import large_sft_local_token_layer as parent
    import large_sft_global_token_stream as attention
    import large_sft_score_delta_attention as current
    import large_sft_persistent_score_delta_run as persistent


def provider(layer,torch,total,device):
    cursor=SimpleNamespace(window=('forward',layer.index))
    def state():return current.ownership.State(torch,cursor,total,(0,1,2,3),32140)
    control,stream=state(),state()
    warm=dict(objective=1,joint_calls=0)
    def selected(_torch):return (control if layer.mode=='control' else stream),warm
    from types import FunctionType
    factory=FunctionType(current.create.__code__,{**vars(current),'state':selected},'create')
    factory.__kwdefaults__=dict(current.create.__kwdefaults__)
    forward=factory(torch,enabled=True).forward
    core=current.backward.packing.parent.packed.create(torch,enabled=True)
    namespace={**vars(current),'state':selected,'_persistent':persistent.kernel}
    exec(compile(persistent.source(),__file__+':original_persistent_PDS','exec'),namespace)
    backward,_,_=namespace['compute'](torch,core)
    operation=inspect.getclosurevars(backward).nonlocals['operation']
    step=attention.compile_step(current.source(),operation.__globals__)
    native,_,_=current.backward.compute(torch,core)
    artifacts=current.forward.ARTIFACTS
    exporter=current.exporter.bind(torch,str(artifacts/'research_sources/SoftMax.cu'),
        str(artifacts/'research_sources/pytorch-LICENSE'),str(artifacts/'native_softmax_stats_build_v1'))
    def export(logits,start,length):
        high,low,p,statistics=exporter.pack(logits,start,length,True)
        stream.export(statistics,start,length)
        return high,low,p
    native_step=attention.compile_step(current.backward.source(),{**native.__globals__,'_native_probability':export})
    def control_vjp(q,k,v,incoming,window):
        assert window is None
        cursor.window=('backward',layer.index)
        result=backward(torch,q,k,v,None,incoming)
        control.finish()
        cursor.window=('forward',layer.index)
        return result
    class Frame(attention.Frame):
        def begin_backward(self):
            super().begin_backward()
            cursor.window=('backward',layer.index)
            self.context=stream.compute(total,4);self.context.__enter__()
            self.ring=SimpleNamespace(cursor=self.backward_cursor)
        def backward(self,*args):
            result=super().backward(*args)
            if self.backward_cursor.position==0:
                self.context.__exit__(None,None,None);self.context=None
                stream.finish()
            return result
    layer.statistics=(control,stream)
    return SimpleNamespace(forward=forward,vjp=control_vjp),Frame(torch,total,device,native_step,step)


def constructor_source():
    original=textwrap.dedent(inspect.getsource(parent.Layer.__init__))
    before='''    self.core=attention.current.create(torch,enabled=True)
    original=inspect.getclosurevars(self.core.forward).nonlocals['compute']
    namespace=dict(original.__globals__)
    exec(compile(attention.forward_source(),__file__+':native_forward_range','exec'),namespace)
    device=torch.device('cuda',torch.cuda.current_device())
    self.frame=attention.Frame(torch,total,device,namespace['_compute'])
'''
    after='''    device=torch.device('cuda',torch.cuda.current_device())
    self.core,self.frame=_global_provider(self,torch,total,device)
'''
    return parent.attention.replace(original,[
        ('assert index%6!=5 and self.module.self_attn.sliding_window==1024',
         'assert index%6==5 and self.module.self_attn.sliding_window is None',1),
        (before,after,1),
        ('layer.core.forward(q,k,v,1024)','layer.core.forward(q,k,v,None)',1),
        ('layer.core.vjp(*ctx.saved_tensors,incoming,1024)','layer.core.vjp(*ctx.saved_tensors,incoming,None)',1),
        ('layer.frame.forward_operation(torch,q,layer.frame.k,layer.frame.v,1024,',
         'layer.frame.forward_operation(torch,q,layer.frame.k,layer.frame.v,None,',1),
    ])


_namespace={**vars(parent),'_global_provider':provider}
exec(compile(constructor_source(),__file__+':global_constructor_inverse','exec'),_namespace)


class Layer(parent.Layer):
    __init__=_namespace['__init__']

    def interface(self,module,q,k,v,mask,dropout=0.,scaling=1.,**kwargs):
        assert module is self.module.self_attn and float(dropout)==0 and float(scaling)==1.
        assert mask is None and module.sliding_window is None
        return (self.control if self.mode=='control' else self.stream_attention)(q,k,v),None

    def finish(self):
        report=super().finish()
        assert self.frame.context is None
        for state in self.statistics:state.finish()
        report['global_statistics']=[state.report() for state in self.statistics]
        assert report['global_statistics'][1]['warm_duplicates']==self.statistics[1].stored
        return report
