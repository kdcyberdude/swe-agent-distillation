import pytest

from benchmarks.training_perf import large_sft_fresh_service_analysis as audit


def program(tasks):return [dict(kind='compute',task=list(task)) for task in tasks]


def test_dependency_chain_includes_forward_backward_peers_and_real_overlap():
    a=('F',0,0,0);b=('F',0,1,0);c=('B',0,1,0);d=('B',0,0,0)
    result=audit.fixed_order([program([a,d]),program([b,c])],dict(zip([a,b,c,d],[1.,2.,3.,4.])))
    assert result['seconds']==10. and result['path']==[list(t) for t in [a,b,c,d]]
    e=('F',1,0,0);f=('F',1,1,0);g=('B',1,1,0);h=('B',1,0,0)
    result=audit.fixed_order([program([a,e,d,h]),program([b,c,f,g])],{t:1. for t in [a,b,c,d,e,f,g,h]})
    assert result['seconds']==6. and sum(result['path_seconds_by_stage'])==6.


def test_cyclic_order_duplicate_cost_and_nonfinite_service_reject():
    a=('F',0,0,0);b=('F',0,1,0);c=('B',0,1,0);d=('B',0,0,0);costs={t:1. for t in [a,b,c,d]}
    with pytest.raises(AssertionError,match='cycle'):audit.fixed_order([program([d,a]),program([b,c])],costs)
    with pytest.raises(AssertionError):audit.fixed_order([program([a,a,d]),program([b,c])],costs)
    with pytest.raises(AssertionError):audit.fixed_order([program([a,d]),program([b,c])],{**costs,a:float('nan')})


def test_measured_packets_require_exact_order_tail_and_no_duplicates():
    lengths=[32140,32101,32212,32142,32078,32157];tasks=[];samples=[]
    for phase in ('F','B'):
        for doc,total in enumerate(lengths):
            for chunk in (range(32) if phase=='F' else reversed(range(32))):
                tasks.append((phase,doc,0,chunk));start=chunk*1024
                samples.append(dict(phase='forward' if phase=='F' else 'backward',document=doc,start=start,end=min(start+1024,total),
                    CUDA_stream_span_seconds=.1,CPU_start_monotonic_seconds=0.,CPU_stop_monotonic_seconds=.1))
    profile=dict(samples=samples,counts=dict(forward=192,backward=192,reset=0,head=0))
    costs,_=audit.packets(profile,program(tasks),0,lengths);assert len(costs)==384
    for changed in (samples[:-1],samples+[samples[0]], [{**samples[0],'end':1023}]+samples[1:]):
        with pytest.raises(AssertionError):audit.packets({**profile,'samples':changed},program(tasks),0,lengths)
