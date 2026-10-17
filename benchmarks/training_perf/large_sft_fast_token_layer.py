"""Skip cached native forward work while retaining the original input VJPs.

The attention replay value is unused because O is retained. Return a zero
placeholder with the original layout and inject the original attention VJP.
O/gate/up/down retain their original autograd nodes and frozen-weight VJPs.
The separate decoder operation probe must verify all output/gradient bits.
"""
import inspect
import textwrap

try:
    from . import large_sft_local_token_layer as local
    from . import large_sft_global_token_layer as global_layer
except ImportError:
    import large_sft_local_token_layer as local
    import large_sft_global_token_layer as global_layer


def constructor_source(global_attention):
    source=(global_layer.constructor_source() if global_attention else
        textwrap.dedent(inspect.getsource(local.Layer.__init__)))
    window='None' if global_attention else '1024'
    return local.attention.replace(source,[
        ("self.saved_fields={};self.replay_calls=0",
         "self.saved_fields={};self.replay_calls=0\n    self.skipped_attention_replays=0\n"
         "    self.projection_reuses={kind:0 for kind in KINDS.values()}",1),
        ("            # Warm operation check computes the real attention/O values too.\n"
         f"            return layer.frame.forward_operation(torch,q,layer.frame.k,layer.frame.v,{window},\n"
         "                _start=layer.start,_end=layer.start+q.shape[2])",
         "            layer.skipped_attention_replays+=1\n"
         "            return torch.zeros_like(q.transpose(1,2),memory_format=torch.contiguous_format)",1),
    ])


def binding_source():
    return local.attention.replace(textwrap.dedent(inspect.getsource(local.Layer.binding)),[
        ("                expected=original_native(inputs,spec)\n"
         "                assert self.torch.equal(result.view(self.torch.int16),expected.view(self.torch.int16)),(self.start,kind,'Cached native projection differs')\n"
         "                self.native_checks[kind]+=1",
         "                self.projection_reuses[kind]+=1",1),
    ])


def finish(self):
    self.values.finish();self.frame.ring.cursor.finish()
    assert self.replay_calls==self.skipped_attention_replays==32
    assert all(n==0 for n in self.native_checks.values())
    assert all(n==32 for n in self.projection_reuses.values())
    report=dict(native_projection_checks=self.native_checks,projection_reuses=self.projection_reuses,
        replay_calls=self.replay_calls,skipped_attention_replays=self.skipped_attention_replays,
        attention_calls=self.frame.ring.cursor.calls,value_cache=self.values.report())
    if hasattr(self,'statistics'):
        assert self.frame.context is None
        for state in self.statistics:state.finish()
        report['global_statistics']=[state.report() for state in self.statistics]
        assert report['global_statistics'][1]['warm_duplicates']==0
    return report


def make_class(global_attention):
    namespace={**vars(local),'_global_provider':global_layer.provider}
    exec(compile(constructor_source(global_attention),__file__+':cached_constructor','exec'),namespace)
    exec(compile(binding_source(),__file__+':cached_binding','exec'),namespace)
    parent=global_layer.Layer if global_attention else local.Layer
    return type('GlobalLayer' if global_attention else 'LocalLayer',(parent,),
        dict(__init__=namespace['__init__'],binding=namespace['binding'],finish=finish))


LocalLayer=make_class(False)
GlobalLayer=make_class(True)
