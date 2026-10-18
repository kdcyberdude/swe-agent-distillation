from copy import deepcopy
import pytest

from benchmarks.training_perf.large_sft_marlin_resource_readout import witness


def trace():
    return dict(deviceProperties=[dict(id=3,numSms=128,regsPerMultiprocessor=65536)],traceEvents=[
        dict(ph='X',cat='kernel',name='marlin::Marlin',ts=1000,dur=2000,
            args=dict(device=3,grid=[128,1,1],block=[256,1,1],**{'registers per thread':255})),
        dict(ph='X',cat='kernel',name='finite_sleep',ts=0,dur=20000,
            args=dict(device=3,grid=[1,1,1],block=[1,1,1],**{'registers per thread':8}))])


def test_actual_overlap_and_register_allocation_exclude_same_SM():
    result=witness(trace())
    assert result['overlap_fraction']==1 and result['compute_registers_per_CTA']==65536
    assert result['holder_registers_per_CTA']==256
    assert result['simultaneous_same_SM_residency_excluded_by_registers']


def test_nonoverlap_extra_kernel_and_resident_resource_mismatch_are_rejected():
    for key,value in (('ts',5000),('dur',1000)):
        data=trace();data['traceEvents'][1][key]=value
        with pytest.raises(AssertionError,match='did not cover'):witness(data)
    data=trace();data['traceEvents'].append(deepcopy(data['traceEvents'][1]))
    with pytest.raises(AssertionError,match='one native Marlin'):witness(data)
    data=trace();data['traceEvents'][0]['args']['registers per thread']=64
    with pytest.raises(AssertionError,match='Register evidence'):witness(data)
    data=trace();data['traceEvents'][1]['args']['device']=6
    with pytest.raises(AssertionError):witness(data)
