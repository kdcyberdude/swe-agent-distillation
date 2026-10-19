"""Deferred integer MLP encoding inside the existing root-anchor binding.

Warm records declare capacities and compile/check each N before measurement.
Every encoded field borrow seals its complete document before decoding. Keep
all original slot, decoder, pending-gradient and release guards. Actual model
fit/performance remains unqualified until the bounded stage/model proofs pass.
"""
from contextlib import contextmanager
import inspect
from threading import get_ident
import textwrap
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_bounded_MLP_cache as old
    from . import large_sft_root_anchor_cache as roots
    from . import large_sft_runtime_capacity_lossless as runtime
except ImportError:
    import large_sft_bounded_MLP_cache as old
    import large_sft_root_anchor_cache as roots
    import large_sft_runtime_capacity_lossless as runtime

ACTIVE=None


def validate_slice(original,metadata,packed_bytes,offset,count):
    if 'group' not in metadata:return original(metadata,packed_bytes,offset,count)
    group=metadata['group']
    assert group.state=='passed' and any(row is metadata for row in group.records),'Seal the exact bounded record before field decode'
    assert 'escaped_blocks' not in metadata,'Bounded capacity is not an actual escape count'
    # The native validator checks storage length, not the contents of unused
    # capacity. Use a private layout view; retain honest capacity metadata.
    layout={**metadata,'escaped_blocks':metadata['reserved_escape_blocks']}
    return original(layout,packed_bytes,offset,count)


def method(function,before,after,scope):
    source=textwrap.dedent(inspect.getsource(function))
    changed=roots.local.replace(source,[(before,after,1)])
    namespace={**function.__globals__,**scope}
    exec(compile(changed,__file__+':'+function.__name__,'exec'),namespace)
    return namespace[function.__name__]


class Binding:
    def __init__(self):
        self.owner=get_ident();self.current=None;self.warmed=set();self.live=set()
        self.proof=dict(restored=False,cache_visits=0,finished_cache_visits=0,
            native_warm_encodes=0,deferred_encodes=0,overflow_checks=0,field_borrows=0,
            warmed_record_values=[],warm_full_record_word_checks=0,all_groups_and_flags_released=False)

    def thread(self):assert get_ident()==self.owner,'Codec binding belongs to the native training thread'

    def warm(self,torch,value,capacity):
        self.thread();n=value.numel()
        if n in self.warmed:return
        group=runtime.Group(torch,value.device);packed,metadata=group.encode(value,capacity);group.check()
        restored=runtime.decode(torch,packed,metadata)
        assert torch.equal(value.view(torch.int16),restored.view(torch.int16)),'Warm runtime-capacity record differs'
        del packed,restored
        group.records.clear();group.overflow=None
        self.warmed.add(n);self.proof['warmed_record_values']=sorted(self.warmed)
        self.proof['warm_full_record_word_checks']+=1

    def seal(self,state):
        self.thread()
        if not state.compressed_GPU_MLP or state.learning:return
        group=state.group;assert group is not None and group.state in ('open','passed')
        if group.state=='open':
            state.forward_cursor.finish()
            assert len(group.records)==state.codec_proof['record_encodes']==(state.total+1023)//1024
            group.check();state.codec_proof['overflow_checks']+=1
            state.codec_proof['passed_before_first_decode']=True;self.proof['overflow_checks']+=1


@contextmanager
def binding():
    global ACTIVE
    assert roots.BOUND and ACTIVE is None,'Install inside the existing root-anchor binding'
    state=Binding();ACTIVE=state;cls=roots.cache.Cache
    previous={name:getattr(cls,name) for name in ('begin','put','take','finish','report')}
    read=roots.Roots.read_encoded;encode=runtime.native.encode;slice_validate=roots.sliced.validate
    def check_slice(*args):return validate_slice(slice_validate,*args)
    bounded=SimpleNamespace(**{**vars(runtime),'native':SimpleNamespace(**{**vars(runtime.native),'encode':encode})})
    begin_native=method(old.Cache.begin,'super().begin(total)','_native_begin(self,total)',
        dict(bounded=bounded,_native_begin=previous['begin']))
    finish_native=method(old.Cache.finish,'super().finish()','_native_finish(self)',
        dict(bounded=bounded,_native_finish=previous['finish']))
    report_native=method(old.Cache.report,'super().report()','_native_report(self)',
        dict(_native_report=previous['report']))
    encode_record=FunctionType(old.Cache.encode_record.__code__,{**old.Cache.encode_record.__globals__,'bounded':bounded},'encode_record')

    def begin(self,total):
        state.thread()
        if not hasattr(self,'group'):self.group=None
        if self.compressed_GPU_MLP and not hasattr(self.pool,'lossless_capacities'):self.pool.lossless_capacities={}
        begin_native(self,total)
        if self.compressed_GPU_MLP:
            state.proof['cache_visits']+=1
            if self.group is not None:state.live.add(id(self.group))

    def encode_current(torch,value):
        current=state.current
        if current is None:return encode(torch,value)
        state.thread()
        if not current.learning:assert value.numel() in state.warmed,'Measured record N was not compiled and checked during warm-up'
        packed,metadata=encode_record(current,torch,value)
        if current.learning:
            start=(current.forward_cursor.position-1)//1024*1024
            state.warm(torch,value,current.capacities[start]['capacity'])
            state.proof['native_warm_encodes']+=1
        else:
            state.proof['deferred_encodes']+=1
        return packed,metadata

    def put(self,*args):
        if not self.compressed_GPU_MLP:return previous['put'](self,*args)
        state.thread();assert state.current is None;state.current=self
        try:return previous['put'](self,*args)
        finally:state.current=None

    def read_encoded(self,cache,*args):
        self.stream_check();cache.check(args[0]);state.seal(cache)
        state.proof['field_borrows']+=1
        return read(self,cache,*args)

    def take(self,*args):
        result=previous['take'](self,*args)
        if self.compressed_GPU_MLP:self.codec_proof['record_decodes']+=1
        return result

    def finish(self):
        group=self.group if self.compressed_GPU_MLP else None
        finish_native(self)
        if self.compressed_GPU_MLP:
            if group is not None:
                assert not group.records and group.overflow is None
                state.live.remove(id(group))
            state.proof['finished_cache_visits']+=1

    installed=dict(begin=begin,put=put,take=take,finish=finish,report=report_native)
    try:
        for name,function in installed.items():setattr(cls,name,function)
        roots.Roots.read_encoded=read_encoded;runtime.native.encode=encode_current;roots.sliced.validate=check_slice
        yield state.proof
        assert state.current is None and not state.live
        assert state.proof['cache_visits']==state.proof['finished_cache_visits']
        state.proof['all_groups_and_flags_released']=True
    finally:
        for name,function in installed.items():
            assert getattr(cls,name) is function
            setattr(cls,name,previous[name])
        assert roots.Roots.read_encoded is read_encoded and runtime.native.encode is encode_current and roots.sliced.validate is check_slice
        roots.Roots.read_encoded=read;runtime.native.encode=encode;roots.sliced.validate=slice_validate
        ACTIVE=None;state.proof['restored']=True
