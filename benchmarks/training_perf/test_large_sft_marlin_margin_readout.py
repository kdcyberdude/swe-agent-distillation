from copy import deepcopy
import pytest
from benchmarks.training_perf.large_sft_marlin_margin_readout import witness


def test_margin_witness_requires_actual124_grid_and_overlap_with_same_native_kernel():
    native=dict(kernel_name='marlin',holder_name='finite_sleep')
    trace=dict(deviceProperties=[dict(id=3,numSms=128,regsPerMultiprocessor=65536)],traceEvents=[
        dict(ph='X',cat='kernel',name='marlin',ts=1000,dur=1000,args=dict(device=3,grid=[124,1,1],block=[256,1,1],**{'registers per thread':255})),
        dict(ph='X',cat='kernel',name='finite_sleep',ts=0,dur=20000,args=dict(device=3,grid=[1,1,1]))])
    assert witness(trace,native)['overlap_fraction']==1
    for key,value in (('grid',[128,1,1]),('device',6),('registers per thread',64)):
        bad=deepcopy(trace);bad['traceEvents'][0]['args'][key]=value
        with pytest.raises(AssertionError):witness(bad,native)
    bad=deepcopy(trace);bad['traceEvents'][1]['ts']=3000
    with pytest.raises(AssertionError):witness(bad,native)
