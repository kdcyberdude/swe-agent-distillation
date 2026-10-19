import pytest

from benchmarks.training_perf import large_sft_attention_helper_doc_wire as m
from benchmarks.training_perf import large_sft_twohelper_doc_probe as probe


def header(op,seq=0,start=0,end=32212):return (1,op,seq,0,0,41,0,32212,start,end)


def test_whole_KV_and_echo_shape_bounds_preserve_backward_contract():
    assert m.shapes(header(m.PRELOAD))==((1,1,32212,512),)*2
    assert m.byte_count(m.shapes(header(m.PRELOAD)))==65970176
    assert m.shapes(header(m.PRELOAD),True)==()
    assert m.shapes(header(m.ECHO_PRELOAD),True)==m.shapes(header(m.PRELOAD))
    tail=header(m.BACKWARD,start=31744)
    assert m.shapes(tail)==m.parent.shapes(tail)
    for bad in (header(m.PRELOAD,end=1024),header(m.PRELOAD,start=1024),(*header(m.PRELOAD)[:7],32769,0,32769)):
        with pytest.raises(AssertionError):m.shapes(bad)


def test_one_preload_and_exact_native_reverse_packets_close_frame():
    ledger=m.Ledger(1);ledger.accept(header(m.ECHO_PRELOAD))
    ledger.accept(header(m.PRELOAD,1));assert ledger.live[0,0,41,0]['forward']==32212
    for seq,start in enumerate(reversed(range(0,32212,1024)),2):
        ledger.accept(header(m.BACKWARD,seq,start,min(start+1024,32212)))
    assert ledger.preloads==1 and ledger.backwards==32 and not ledger.live
    ledger.accept(header(m.EOF,34,0,0));assert ledger.closed


def test_new_probe_only_coalesces_preload_and_adds_exact_whole_payload_echo():
    assert probe.rank_main.__globals__['wire'] is m
    assert probe.rank_main.__globals__['word_gate'] is probe.reused_word_gate
    assert probe.rank_main.__globals__['owner_gate'] is probe.owner_gate
    assert probe.owner_gate.__globals__['wire'] is m
    assert probe._main.__globals__['rank_main'] is probe.rank_main
    assert probe.rank_main.__module__==probe.__name__
    assert m.Client.submit.__globals__['shapes'] is m.shapes
    assert m.Server.run.__globals__['shapes'] is m.shapes
    assert m.Server.__init__.__globals__['Ledger'] is m.Ledger
