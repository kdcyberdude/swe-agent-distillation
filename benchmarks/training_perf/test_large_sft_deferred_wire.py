from copy import deepcopy

import pytest

from benchmarks.training_perf import large_sft_deferred_wire as wire
from benchmarks.training_perf import large_sft_deferred_wire_probe as probe
from benchmarks.training_perf.test_large_sft_overlap_wire_schedule import compiled


def test_full_natural_program_preserves_every_packet_slot_and_compute_order():
    original=compiled();saved=deepcopy(original)
    changed,proof=wire.defer(original)
    assert original==saved
    assert {k:v for k,v in changed.items() if k!='programs'}=={k:v for k,v in original.items() if k!='programs'}
    assert proof['blocking_drain']==dict(complete=True,transfers=1920,computes=2304,all_buffer_owners_closed=True)
    assert sum(r['compute_rows_crossed'] for r in proof['per_stage'])>0
    for old,new in zip(original['programs'],changed['programs']):
        assert [r for r in old if r['kind']!='recv']==[r for r in new if r['kind']!='recv']
        for row in [r for r in new if r['kind']=='recv']:
            after=new[new.index(row)+1:]
            stop=next(r for r in after if (r['kind']=='compute' and r['input_message']==row['message'])
                or (r['kind']!='compute' and r['peer']==row['peer']))
            assert after[0]==stop


def test_invalid_original_wire_order_is_rejected_before_reordering():
    value=compiled();program=value['programs'][1]
    receives=[i for i,r in enumerate(program) if r['kind']=='recv']
    a,b=receives[:2];program[a],program[b]=program[b],program[a]
    with pytest.raises(AssertionError,match='Original wire program'):wire.defer(value)


def test_runtime_retains_original_waits_and_sends_across_passes(monkeypatch):
    from benchmarks.training_perf.test_large_sft_overlap_wire_runtime import fixture
    api,dist,value,events=fixture()
    monkeypatch.setattr(wire.compiler,'drain',lambda _:dict(complete=True))
    runtime=wire.Runtime(api,dist,value,0)
    for _ in range(2):result=runtime.execute(lambda row,incoming:incoming.clone())
    assert result['passes']==2 and result['sends']==result['receives']==result['computes']==4
    assert result['pending_send_reuses']==2 and not runtime.inputs and not runtime.pending_sends
    assert result['receive_deferral']['policy']==wire.POLICY
    assert events[0][0]=='recv' and events[1][0]=='wait'
    assert wire.Runtime.message is wire.parent.Runtime.message


def test_probe_keeps_all_original_bits_delays_allocator_and_resource_guards():
    assert probe.run.__code__ is probe.parent.run.__code__
    assert probe.run.__globals__['transport'].Runtime is wire.Runtime
    assert probe.run.__globals__['validate_plan'] is probe.parent.parent.validate_plan
    assert probe.run.__globals__['_canary'] is probe.parent.canary
