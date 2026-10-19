from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_attention_helper_gpu3_wire as wire
from benchmarks.training_perf import large_sft_gpu3_helper_probe as probe


def test_fixed_spare_stage_and_head_rebind_no_wire_or_kernel_math():
    assert wire.HEADS=={3:0} and wire.OWNER==4
    ledger=wire.Ledger(3)
    header=(1,wire.PRELOAD,0,0,0,41,0,32212,0,32212);ledger.accept(header)
    assert ledger.live[0,0,41,0]['forward']==32212
    with pytest.raises(AssertionError):wire.Ledger(1)
    for function in (wire.Client.__init__,wire.Client.submit,wire.Server.__init__,wire.Ledger.accept,wire.groups):
        assert function.__globals__['HEADS'] is wire.HEADS
    assert wire.Server.__init__.__globals__['Ledger'] is wire.Ledger
    assert wire.shapes is wire.parent.shapes and wire.frame is wire.parent.frame
    groups=[]
    fake=SimpleNamespace(new_group=lambda **args:groups.append(args) or object())
    wire.groups(fake);assert len(groups)==1 and groups[0]['ranks']==[3,4] and groups[0]['backend']=='gloo'


def test_only_owner_head_count_constant_changes_in_cost_gate():
    proposed=probe.owner_code();original=probe.doc.owner_gate.__code__
    restored=proposed.replace(co_consts=tuple((2,3) if value==(1,2,3) else value for value in proposed.co_consts))
    assert probe.wire.frame.code_identity(restored)==probe.wire.frame.code_identity(original)
    assert probe.owner_gate.__globals__['wire'] is wire and probe._rank.__globals__['wire'] is wire
    assert probe._rank.__globals__['word_gate'] is probe.native.word_gate


def test_one_head_cost_gate_preserves_bounds_and_declares_new_fraction_threshold():
    plan=dict(owner=4,helpers=[3],GPU_UUIDs=['uuid']*6,cases=[[32140,'normal'],[32212,'normal'],[16384,'zero'],[16384,'outlier']],
        performance_totals=[32140,32212],repeats=2,worker_seconds=300,host_GiB=24,GPU_GiB=8,updates=0,
        prospective_saving_seconds_per_update=2.3)
    assert probe.validate_plan(plan) is plan
    with pytest.raises(AssertionError):probe.validate_plan({**plan,'helpers':[1,5]})
