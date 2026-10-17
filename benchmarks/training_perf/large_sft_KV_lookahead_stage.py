"""One shared native stage binding with per-layer QKV lookahead dispatch.

Remove only the standalone layer's outer whole-policy binding. Its descriptor,
geometry, output/version checks and native-cache restoration remain unchanged.
Reset local frames directly to two-block storage without transient32K K/V.
"""
from contextlib import ExitStack,contextmanager
import inspect
import textwrap

try:
    from . import large_sft_local_KV_lookahead as lookahead
except ImportError:
    import large_sft_local_KV_lookahead as lookahead

parent=lookahead.parent


def native_scope_source():
    original=textwrap.dedent(inspect.getsource(lookahead.Layer.binding.__wrapped__))
    prefix='@contextmanager\ndef binding(self):\n    with super().binding():\n'
    assert original.startswith(prefix)
    body=original[len(prefix):]
    assert all(not line.strip() or line.startswith('    ') for line in body.splitlines())
    changed='@contextmanager\ndef native_scope(self):\n'+''.join(
        line[4:] if line.strip() else line for line in body.splitlines(keepends=True))
    assert prefix+''.join('    '+line if line.strip() else line for line in
        changed.split('\n',2)[2].splitlines(keepends=True))==original
    return changed


def reset_source():
    return parent.stage.fast.local.attention.replace(textwrap.dedent(inspect.getsource(parent.stage.Stage.reset)),[
        ('layer.frame=fast.local.attention.Frame','layer.frame=_ring.Frame',1),
    ])


_scope={**vars(lookahead),'_ring':lookahead.ring,'fast':parent.stage.fast}
exec(compile(native_scope_source(),__file__+':remove_duplicate_policy_binding','exec'),_scope)
exec(compile(reset_source(),__file__+':keep_local_ring_on_reset','exec'),_scope)
native_scope=_scope['native_scope'];reset_frames=_scope['reset']


class Stage(parent.Stage):
    def __init__(self,torch,policy,indices,native,total,position_embeddings,*,GPU_MLP=(),verify_native_base=True):
        assert indices and sorted(set(indices))==list(indices) and set(GPU_MLP)<=set(indices)
        self.torch,self.policy,self.native=torch,policy,native
        self.layers=[]
        for index in indices:
            kwargs=dict(GPU_MLP=index in GPU_MLP)
            if index%6!=5:kwargs['verify_native_base']=verify_native_base
            factory=parent.GlobalLayer if index%6==5 else lookahead.Layer
            self.layers.append(factory(torch,policy,index,native,total,position_embeddings[index%6==5],**kwargs))
        self.rows=[tuple(p for p in layer.module.parameters() if p.requires_grad) for layer in self.layers]

    @contextmanager
    def binding(self):
        with parent.stage.binding(self.torch,self.policy,self.native,self.layers),ExitStack() as scopes:
            for layer in self.layers:
                if layer.index%6!=5:scopes.enter_context(native_scope(layer))
            yield self

    def reset(self,total,position_embeddings):
        for layer in self.layers:
            if layer.index%6!=5:assert layer.current_base is None and not layer.preparing
        reset_frames(self,total,position_embeddings)
        for layer in self.layers:
            if layer.index%6==5:continue
            layer.prepared_base=None
            layer.lookahead_prepares=layer.base_captures=layer.base_hits=layer.base_checks=layer.fresh_base_outputs=0
            layer.stub_O=layer.extra_root_bytes=0;layer.extra_events=[]
