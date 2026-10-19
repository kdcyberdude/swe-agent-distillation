from copy import deepcopy

import pytest

from benchmarks.training_perf import large_sft_overlap_wire_schedule as m
from benchmarks.training_perf import large_sft_token_overlap_screen as planner

LENGTHS=(32140,32101,32212,32142,32078,32157)
GPUS=(2,0,3,1,4,5)


def compiled():
    tokens=[[min(1024,total-start) for start in range(0,total,1024)] for total in LENGTHS]
    forward=[[[.02]*32 for _ in range(6)] for _ in range(6)]
    backward=[[[.04]*32 for _ in range(6)] for _ in range(6)]
    result=planner.simulate(forward,backward,tokens,GPUS,capacity=[40960]*5+[max(LENGTHS)],bandwidth=20)
    return m.compile_trace(result['trace'],LENGTHS,GPUS)


def test_receive_ahead_program_completes_all_original_packets_and_natural_tails():
    result=compiled();proof=m.drain(result)
    assert proof==dict(complete=True,transfers=1920,computes=2304,all_buffer_owners_closed=True)
    assert len(result['programs'])==6 and all(count>0 for count in result['input_slots']+result['output_slots'])
    for stage,program in enumerate(result['programs']):
        assert len([row for row in program if row['kind']=='compute'])==384
        assert all(row['peer']==GPUS[row['peer_stage']] for row in program if row['kind']!='compute')
    assert all(wire['end']==LENGTHS[wire['document']] for wire in result['messages'] if wire['start']==31744)


def test_missing_or_changed_natural_tail_transfer_is_detected():
    result=compiled();changed=deepcopy(result)
    row=next(row for row in changed['programs'][1] if row['kind']=='recv' and row['start']==31744)
    row['end']+=1
    with pytest.raises(AssertionError):m.drain(changed)
    changed=deepcopy(result)
    index=next(i for i,row in enumerate(changed['programs'][1]) if row['kind']=='recv')
    del changed['programs'][1][index]
    with pytest.raises((AssertionError,KeyError)):m.drain(changed)


def test_reversed_wire_order_leaves_a_concrete_deadlock_frontier():
    result=compiled();program=result['programs'][1]
    first=next(i for i,row in enumerate(program) if row['kind']=='recv')
    next_recv=next(i for i,row in enumerate(program[first+1:],first+1) if row['kind']=='recv')
    program[first],program[next_recv]=program[next_recv],program[first]
    proof=m.drain(result)
    assert not proof['complete'] and proof['frontier']
