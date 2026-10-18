"""Scoped exact ANS fields inside the qualified copy-stream root cache.

Retain raw host fields, root epilogues, document/slot checks and field reuse.
Only compressed GPU MLP records and their partial decoder change. Native
owners are compute-stream bounded and close before leaving this binding.
"""
from contextlib import contextmanager
from types import FunctionType

try:
    from . import large_sft_root_anchor_copy_stream_cache as parent
    from . import large_sft_ans_field_records as records
except ImportError:
    import large_sft_root_anchor_copy_stream_cache as parent
    import large_sft_ans_field_records as records

base=parent.parent.parent.parent


def read_encoded(backend,roots,state,start,names):
    roots.stream_check();state.check(start)
    packed,metadata=state.encoded[start]
    packed.record_stream(roots.torch.cuda.current_stream(roots.device))
    tokens=roots.size(start,state)
    assert metadata['tokens']==tokens
    decoded=backend.decode(roots.torch,packed,metadata,names)
    assert list(decoded)==names
    widths=dict(base.values.MLP)
    for name,value in decoded.items():
        key=state.root_index,start,name
        assert key not in roots.data and value.numel()==tokens*widths[name]
        roots.data[key]=roots.row(value.view(1,tokens,widths[name]))
    state.root_decode_launches+=len(decoded)
    roots.observe()


@contextmanager
def binding(plan,*,debug=True):
    assert not base.BOUND
    backend=records.Backend(plan)
    original_put=base.cache.Cache.put
    assert original_put.__globals__['codec'] is base.cache.parent.codec
    put=FunctionType(original_put.__code__,{**original_put.__globals__,'codec':backend},
        original_put.__name__,original_put.__defaults__,original_put.__closure__)
    put.__kwdefaults__=original_put.__kwdefaults__
    original_read=base.Roots.read_encoded
    base.cache.Cache.put=put
    proof={}
    try:
        with parent.binding(debug=debug) as proof:
            root_report=base.cache.Cache.report
            def read(self,state,start,names):return read_encoded(backend,self,state,start,names)
            def report(self):
                row=root_report(self)
                row['ANS_integer_field_unpack_launches']=row.pop('integer_MLP_field_decode_launches')
                row['MLP_codec_decode_counter_scope']='Completed logical records; ANS batch calls and integer unpack launches are separate. Native internal kernel launches are not counted.'
                row['GPU_MLP_codec']='ANS_sign_mantissa_exponent_fields_v1' if self.compressed_GPU_MLP else None
                return row
            base.Roots.read_encoded=read
            base.cache.Cache.report=report
            try:
                yield proof
            finally:
                assert base.Roots.read_encoded is read and base.cache.Cache.report is report
                base.Roots.read_encoded=original_read
                base.cache.Cache.report=root_report
                if backend.codec is not None and not backend.closed:
                    proof['ANS_field_records']=backend.close()
    finally:
        assert base.cache.Cache.put is put
        base.cache.Cache.put=original_put
        proof['ANS_source_binding_restored']=True
