from types import SimpleNamespace
from benchmarks.training_perf import large_sft_fresh_GPU4_high_stats_frame as frame,large_sft_fresh_GPU4_high_stats_probe as probe


def test_only_single_product_frame_exporter_changes_and_dual_controls_stay_original():
    assert frame.source().replace(frame.AFTER,frame.BEFORE,1)==frame.parent.single_frame.source()
    assert frame._provider.__globals__['_single_stats'] is frame.high_stats
    assert frame._provider.__globals__['current'] is frame.parent._provider.__globals__['current']
    assert frame._provider.__globals__['current'].exporter is frame.high_stats.parent
    assert frame._provider.__globals__['persistent'] is frame.parent._provider.__globals__['persistent']


def test_composition_preserves_frame_forward_joint_backend_and_pending_identity(monkeypatch):
    def original():pass
    original.__globals__['_joint']=object()
    value=SimpleNamespace(backward_operation=original,forward_operation=object(),pending=object())
    before=dict(vars(value));core=object()
    monkeypatch.setattr(frame,'high_provider',lambda *args:(core,value))
    actual,result=frame.provider(None,None,32212,None)
    assert actual is core and result is value
    assert value.forward_operation is before['forward_operation'] and value.pending is before['pending']
    assert value.backward_operation.__globals__['_joint'] is original.__globals__['_joint']
    assert value.backward_operation.__globals__['_accumulate'] is frame.pending.accumulate


def test_all_fixed_FP64_word_zero_and_cost_pairing_checks_survive_the_explicit_new_scope():
    source=probe.change(probe.parent.source(),probe.SEAMS)
    for before,after in reversed(probe.SEAMS):source=source.replace(after,before,1)
    assert source==probe.parent.source()
    source=probe.change(probe.inspect.getsource(probe.parent.parent.backward),probe.TIMING_SEAMS)
    for before,after in reversed(probe.TIMING_SEAMS):source=source.replace(after,before,1)
    assert source==probe.inspect.getsource(probe.parent.parent.backward)
    assert probe.main.__globals__['fp64'] is probe.parent.parent.fp64
    assert probe.main.__globals__['capture'] is probe.parent.capture
