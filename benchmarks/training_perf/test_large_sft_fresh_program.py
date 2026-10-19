from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_fresh_program as m
from benchmarks.training_perf import large_sft_six_document_KV as memory


def program():
    forward=[[[.02]*32 for _ in range(6)] for _ in range(6)]
    backward=[[[.04]*32 for _ in range(6)] for _ in range(6)]
    return m.build(forward,backward)


def test_all_natural_packets_drain_and_coloring_replays_actual_KV_ledger_twice():
    result=program();chosen=result['records'][1]
    assert m.wire.drain(chosen['compiled'])==dict(complete=True,transfers=1920,computes=2304,all_buffer_owners_closed=True)
    for stage in chosen['stages']:
        mapping=[stage['page_mapping'][str(doc)] for doc in range(6)];assert memory.slots(mapping)==stage['peak_live_KV_pages']
        ledger=memory.Replay(mapping);waits=[];stream=SimpleNamespace(wait_event=waits.append);event=SimpleNamespace(query=lambda:False)
        for _ in range(2):
            ledger.begin();begun=set()
            for phase,doc,start,end in stage['operation_sequence']:
                if phase=='F':ledger.write(doc,start,end,stream)
                else:
                    if doc not in begun:ledger.begin_backward(doc);begun.add(doc)
                    ledger.read(doc,start,end);ledger.retire(doc,start,end,event)
                    if start==0:ledger.finish(doc)
            assert not ledger.live and ledger.mode==['closed']*6
        assert ledger.acquires==ledger.releases==192 and ledger.peak==stage['peak_live_KV_pages']
        assert ledger.pending_reuses==len(waits)>0


def test_policy_extension_inverts_to_unchanged_dependency_and_capacity_planner():
    restored=m.source()
    for before,after in reversed(m.SEAMS):restored=restored.replace(after,before,1)
    assert restored==m.inspect.getsource(m.planner.simulate)


def test_missing_or_duplicated_packet_rejected_before_owner_coloring():
    forward=[[[.02]*32 for _ in range(6)] for _ in range(6)];backward=[[[.04]*32 for _ in range(6)] for _ in range(6)]
    parts=[[min(1024,total-start) for start in range(0,total,1024)] for total in m.LENGTHS]
    trace=m.simulate(forward,backward,parts,m.GPUS,capacity=[40960]*5+[max(m.LENGTHS)],bandwidth=12)['trace']
    bad=deepcopy(trace);index=next(i for i,r in enumerate(bad) if r['task'][2]==0);del bad[index]
    with pytest.raises(AssertionError):m.color(bad,0)
    bad=deepcopy(trace);indices=[i for i,r in enumerate(bad) if r['task'][2]==0];bad[indices[1]]=deepcopy(bad[indices[0]])
    with pytest.raises(AssertionError):m.color(bad,0)


def test_two_full_forward_documents_cannot_exceed_native_21_page_limit():
    sequence=[]
    for phase,docs in [('F',[0,1]),('B',[0,1]),('F',[2,3,4,5]),('B',[2,3,4,5])]:
        for doc in docs:
            for chunk in (range(32) if phase=='F' else reversed(range(32))):sequence.append((phase,doc,0,chunk))
    trace=[dict(task=task,start=float(i),stop=i+.5) for i,task in enumerate(sequence)]
    with pytest.raises(AssertionError):m.color(trace,0)


def test_planning_never_claims_measured_cost_or_model_fit():
    result=program()
    assert not result['actual_GPU_executed'] and not result['model_memory_admitted'] and not result['MFU_qualified']
    assert all(row['costs_are_ordering_proxies'] for row in result['records'])
