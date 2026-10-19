"""Opt-in single-KV current-provider frame for a future helper operation gate.

One physical head is represented locally as head0 with its eight query heads.
The caller owns physical-head/document transport identity. Native query256,
statistics bytes, persistent FP32 gradients and high-only P/dS stay unchanged.
No transport, model integration, numerical or performance admission.
"""
from contextlib import contextmanager
import inspect
import textwrap
from types import SimpleNamespace

try:
    from . import large_sft_single_bf16_high_frame as parent
    from . import large_sft_global_token_stream as traversal
    from . import large_sft_softmax_stats_cache as ownership
except ImportError:
    import large_sft_single_bf16_high_frame as parent
    import large_sft_global_token_stream as traversal
    import large_sft_softmax_stats_cache as ownership


def replace(source,seams):
    changed=source
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed


def method(original,seams):
    source=replace(textwrap.dedent(inspect.getsource(original)),seams)
    scope=dict(original.__globals__)
    exec(compile(source,__file__+':single_KV_'+original.__name__,'exec'),scope)
    return scope[original.__name__]


class State(ownership.State):
    __init__=method(ownership.State.__init__,[
        ('assert tuple(owned_heads) in ((0,1,2,3),(1,2,3))','assert tuple(owned_heads)==(0,)')])
    export=method(ownership.State.export,[('head = index % 4','head = 0')])
    take=method(ownership.State.take,[('head = first+4-context[\'kv_heads\']','head = 0')])
    finish=method(ownership.State.finish,[
        ('all(count % 4 == 0 for count in self.forward_calls.values())',
         'all(count == planes(self.total) for count in self.forward_calls.values())')])

    @contextmanager
    def compute(self,total,kv_heads):
        assert self.context is None and self.cursor.window[0]=='backward'
        assert total==self.total and kv_heads==1,'One local KV head on the same document'
        context=dict(total=total,kv_heads=kv_heads,remote=False,calls=0)
        self.context=context
        yield
        assert context['calls']==ownership.planes(total),'Incomplete single-head probability visitation'
        self.context=None


class Frame(traversal.Frame):
    __init__=method(traversal.Frame.__init__,[('shape=(1,4,total,512)','shape=(1,1,total,512)')])
    forward=method(traversal.Frame.forward,[
        ('(1,32,end-start,512)','(1,8,end-start,512)'),
        ('(1,4,end-start,512)','(1,1,end-start,512)')])
    backward=method(traversal.Frame.backward,[('(1,end-start,32,512)','(1,end-start,8,512)')])


def provider_source():
    return replace(parent.single_frame.source(),[
        ('(0,1,2,3),32140','(0,),32140'),
        ('self.context=stream.compute(total,4)','self.context=stream.compute(total,1)')])


_scope=dict(parent._scope)
_scope['attention']=SimpleNamespace(**{**vars(traversal),'Frame':Frame})
_scope['current']=SimpleNamespace(**{**vars(_scope['current']),
    'ownership':SimpleNamespace(**{**vars(ownership),'State':State})})
exec(compile(provider_source(),__file__+':one_head_current_provider','exec'),_scope)
_provider=_scope['provider']


def provider(layer,torch,total,device):
    _,frame=_provider(layer,torch,total,device)
    return parent.single.create(torch,enabled=True),frame
