from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_global_token_layer_probe_v2 as candidate


def test_actual_generated_warm_replay_reproduces_missing_state_then_forwards_exact_range():
    calls=[]
    def operation(torch,q,k,v,window,*,_state,_start,_end):
        calls.append((q,k,v,window,_state,_start,_end));return 'native result'
    class Function:
        @classmethod
        def apply(cls,*args):
            context=SimpleNamespace(save_for_backward=lambda *_:None)
            return cls.forward(context,*args)
    torch=SimpleNamespace(autograd=SimpleNamespace(Function=Function),device=lambda *_:object(),
        cuda=SimpleNamespace(current_device=lambda:0,Stream=lambda **_:object()))
    policy=SimpleNamespace(text_model=SimpleNamespace(layers={59:SimpleNamespace(self_attn=SimpleNamespace(sliding_window=None))}))
    values=SimpleNamespace(Cache=lambda *_:SimpleNamespace(begin=lambda _:None))
    def provider(*_):return object(),SimpleNamespace(forward_operation=operation,k='prefix K',v='prefix V')
    def make(initializer):
        function=FunctionType(initializer.__code__,{**initializer.__globals__,'values':values,'_global_provider':provider},'__init__')
        execution=object.__new__(candidate.Layer)
        function(execution,torch,policy,59,None,32212,())
        execution.mode='replay';execution.start=1024
        return execution
    query=SimpleNamespace(shape=(1,32,1024,512))
    broken=make(candidate.parent.layer.Layer.__init__)
    with pytest.raises(TypeError,match='_state'):broken.stream_attention(query,None,None)
    assert calls==[]
    fixed=make(candidate.Layer.__init__)
    assert fixed.stream_attention(query,None,None)=='native result'
    assert calls==[(query,'prefix K','prefix V',None,None,1024,2048)]


def test_only_the_unused_forward_state_keyword_changes_the_constructor():
    source=candidate.constructor_source()
    assert source.replace('_state=None,_start=','_start=',1)==candidate.parent.layer.constructor_source()
    compile(candidate.parent.source(),'unchanged native global probe','exec')
