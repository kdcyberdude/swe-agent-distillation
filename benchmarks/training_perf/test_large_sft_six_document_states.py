from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_six_document_states as m
from benchmarks.training_perf.test_large_sft_document_stage import Stage,Frame


class Execution(Stage):
    def recycle(self,total,positions,document):
        self.layers[0].frame=Frame(document);self.layers[0].values=object()


def executions(count):
    common=(object(),object(),SimpleNamespace(),object(),object())
    return [Execution(doc,*common) for doc in range(count)]


@pytest.mark.parametrize('count',[2,3])
def test_one_stable_binding_follows_all_six_owners_through_live_neighbor_recycle(count):
    states=executions(count);documents=m.Documents(states);value=object();parameter=states[0].rows[0][0]
    with documents.binding():
        callback=states[0].native.callback
        for doc in range(count):assert documents.call(doc,'forward',value,0)==(value,doc,0)
        for doc in range(6):
            documents.call(doc,'begin_backward')
            assert documents.call(doc,'backward',0,value,[parameter])==(value,doc,0)
            assert documents.call(doc,'finish')['document']==doc
            if doc+count<6:
                neighbors=[state.layers[0].frame for index,state in enumerate(states) if index!=doc%count]
                documents.recycle(doc%count,32140,'positions',doc+count)
                assert documents.call(doc+count,'forward',value,0)==(value,doc+count,0)
                assert neighbors==[state.layers[0].frame for index,state in enumerate(states) if index!=doc%count]
            assert states[0].native.callback is callback
    assert documents.next_backward_document==6 and documents.finished==set(range(count))
    assert not documents.bound and not documents.busy and not hasattr(states[0].native,'callback')


def test_original_backward_order_single_active_document_and_finished_slot_guards():
    states=executions(3);documents=m.Documents(states)
    with pytest.raises(AssertionError,match='All six document lifetimes'):
        with documents.binding():
            with pytest.raises(AssertionError):documents.call(1,'begin_backward')
            with pytest.raises(AssertionError):documents.recycle(0,32140,None,3)
            documents.call(0,'begin_backward')
            with pytest.raises(AssertionError):documents.call(1,'begin_backward')
            with pytest.raises(AssertionError):documents.call(1,'backward',0,None,states[0].rows[0])
            documents.call(0,'finish')
            with pytest.raises(AssertionError):documents.call(0,'forward',None,0)
            with pytest.raises(AssertionError):documents.recycle(0,32140,None,4)
            documents.recycle(0,32140,None,3)
            with pytest.raises(AssertionError):documents.call(0,'forward',None,0)
    assert not documents.bound and not documents.busy and not hasattr(states[0].native,'callback')


def test_constructor_rejects_shared_mutable_state_or_different_trainable_parameters():
    states=executions(3);states[2].layers[0].frame=states[0].layers[0].frame
    with pytest.raises(AssertionError):m.Documents(states)
    states=executions(3);states[2].rows=[(object(),)]
    with pytest.raises(AssertionError):m.Documents(states)
