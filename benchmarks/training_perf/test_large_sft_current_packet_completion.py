from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_current_packet_completion as m

STAGES=((2,0,9),(0,9,21),(3,21,29),(1,29,41),(4,41,48),(5,48,60))


def test_current_timed_arguments_results_warmup_and_failure_are_preserved(monkeypatch):
    events=[]
    class Observer:
        def __init__(self,torch,rank):events.append(('start_before_warmup',rank))
        def submit(self,row,before):events.append(('submit',row))
        def finish(self):return dict(samples=[],closed=True)
    monkeypatch.setattr(m.completion,'Observer',Observer)
    value=object();args=object()
    def original(*arguments):events.append(('original',arguments));return value
    execution=SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:4)),repetition=0,timed=original)
    proof=m.Binding(execution,STAGES)
    assert events==[('start_before_warmup',4)]
    assert execution.timed('forward',2,31744,32212,args,value) is value and events[-1][0]=='original'
    execution.repetition=3
    assert execution.timed('backward',2,31744,32212,args,value) is value
    assert events[-2][1]==('backward',2,31744,32212,args,value)
    assert events[-1]==('submit',dict(rank=4,repetition=3,layer=41,document=2,phase='backward',start=31744,end=32212))
    assert proof.finish()['closed'] and execution.timed is original
    with pytest.raises(AssertionError):proof.finish()


def test_all_updates_and_native_tail_work_expand_without_replay_or_helper_credit():
    proofs=[]
    for rank,first,last in STAGES:
        rows=[]
        for repetition in range(1,14):
            for doc,total in enumerate(m.work.TOKENS):
                for phase in ('forward','backward'):
                    for start in range(0,total,1024):
                        rows.append(dict(rank=rank,repetition=repetition,layer=first,document=doc,phase=phase,start=start,
                            end=min(start+1024,total),enqueue_before_monotonic_seconds=1.,completion_observed_monotonic_seconds=2.))
                if last==60:
                    rows.append(dict(rank=rank,repetition=repetition,layer=60,document=doc,phase='head',start=0,end=total,
                        enqueue_before_monotonic_seconds=1.,completion_observed_monotonic_seconds=2.))
        proofs.append(dict(rank=rank,packet_samples=rows,observed_operations=len(rows),
            all_events_observed_and_observer_thread_closed=True,CPU_lower_before_enqueue_and_upper_after_CUDA_query=True))
    report=m.check_coverage(proofs,STAGES)
    assert report['packet_bounds']==30030 and report['native_operation_bounds']==299598
    assert report['measured_updates']==13 and not report['actual_GPU_execution_verified']
    assert not report['extra_helper_or_replay_work_credited']
    for change in (dict(end=32768),dict(layer=1),dict(repetition=0),dict(phase='reset')):
        bad=deepcopy(proofs);bad[0]['packet_samples'][0].update(change)
        with pytest.raises(AssertionError):m.check_coverage(bad,STAGES)
    bad=deepcopy(proofs);bad[0]['packet_samples'][0]=bad[0]['packet_samples'][1]
    with pytest.raises(AssertionError):m.check_coverage(bad,STAGES)
    bad=deepcopy(proofs);bad[1]['packet_samples'].pop();bad[1]['observed_operations']-=1
    with pytest.raises(AssertionError):m.check_coverage(bad,STAGES)


def test_closed_observer_threads_and_stage_ownership_are_required():
    with pytest.raises(AssertionError):m.owners(STAGES[:-1])
    with pytest.raises(AssertionError):m.owners((*STAGES[:-1],(5,47,60)))
    with pytest.raises(AssertionError):m.check_coverage([],STAGES)
