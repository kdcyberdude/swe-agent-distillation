"""Native four-head forward and original grouped heads1/2/3 backward.

Keep four-head KV/pending storage and public packet geometry. Only the native
statistics ownership/context and backward operand views select three heads.
The caller supplies head0 and assembles the four physical gradient fields.
"""
from types import FunctionType

try:
    from . import large_sft_single_KV_frame as one
except ImportError:
    import large_sft_single_KV_frame as one

high=one.parent


def source():
    return one.replace(high.single_frame.source(),[
        ('(0,1,2,3),32140','(1,2,3),32140'),
        ('self.context=stream.compute(total,4)','self.context=stream.compute(total,3)')])


def provider(layer,torch,total,device):
    scope=dict(high._scope)
    exec(compile(source(),__file__+':original_native_grouped_three_heads','exec'),scope)
    _,frame=scope['provider'](layer,torch,total,device);operation=frame.backward_operation
    def selected(_torch,q,k,v,window,incoming,*,_state,_start,_end):
        assert window is None and q.shape[1]==32 and k.shape[1]==v.shape[1]==4
        return operation(_torch,q[:,8:],k[:,1:],v[:,1:],None,incoming[:,:,8:],
            _state=tuple(value[:,1:] for value in _state),_start=_start,_end=_end)
    frame.backward_operation=FunctionType(selected.__code__,{**selected.__globals__,'_joint':operation.__globals__['_joint']},
        'selected',selected.__defaults__,selected.__closure__)
    return frame,layer.statistics[1]
