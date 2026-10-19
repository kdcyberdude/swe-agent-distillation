import inspect
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_dynamic_capacity_lossless as m


def test_runtime_capacity_source_keeps_every_mask_formula_and_unchanged_group_gate():
    assert m.source().replace(m.AFTER,m.BEFORE,1)==m.parent.source()
    assert m.Group.encode.__code__ is m.parent.Group.encode.__code__
    assert m.Group.encode.__globals__['kernels'] is m.kernels
    assert m.Group.check is m.parent.Group.check and m.decode is m.parent.decode
    assert 'tl.atomic_or(OVERFLOW,1,mask=excess>0' in m.source()


def test_actual_pinned_jit_metadata_has_no_capacity_value_or_alignment_specialization():
    function=m.kernels().pack;parameters={p.name:p for p in function.params}
    capacity=parameters['CAPACITY']
    assert not capacity.is_constexpr and capacity.do_not_specialize and capacity.do_not_specialize_on_alignment
    assert parameters['N'].is_constexpr and function.do_not_specialize==['CAPACITY']
    assert 'if not warmup:' in inspect.getsource(type(function).run)


def test_warmup_is_once_per_owning_device_and_value_count_not_per_record_capacity(monkeypatch):
    calls=[];current=[5];integer=object()
    class Packed:
        def numel(self):return 1000
        def __getitem__(self,index):
            assert index==slice(None,4);return SimpleNamespace(view=lambda dtype:integer)
    packed=Packed();value=SimpleNamespace(numel=lambda:256,view=lambda dtype:'represented_int16')
    torch=SimpleNamespace(int32=object(),int16=object(),cuda=SimpleNamespace(current_device=lambda:current[0]))
    monkeypatch.setattr(m,'_prepared',set())
    monkeypatch.setattr(m,'kernels',lambda:SimpleNamespace(pack=SimpleNamespace(warmup=lambda *a,**k:calls.append((a,k)))))
    m.prepare(torch,value,packed,0);m.prepare(torch,value,packed,2)
    value.numel=lambda:512;m.prepare(torch,value,packed,1)
    current[0]=2;m.prepare(torch,value,packed,4)
    assert len(calls)==3 and m._prepared=={(5,256),(5,512),(2,512)}
    assert calls[0][0]==('represented_int16',integer,integer,packed,integer,256,0,integer)
    assert calls[0][1]==dict(grid=(1,),num_warps=4)
