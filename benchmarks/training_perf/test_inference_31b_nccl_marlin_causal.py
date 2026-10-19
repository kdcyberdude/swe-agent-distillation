import pytest

from inference_31b_nccl_marlin_causal import run_condition


@pytest.mark.parametrize('mode,expected_ms',[('standalone',1),('pending',101),('communication_complete',1)])
def test_measurement_exposes_pending_GPU_delay_but_excludes_completed_communication(mode,expected_ms):
    state=dict(pending=False,waits=0)
    def enqueue():state['pending']=True
    def wait():state['pending']=False;state['waits']+=1
    def measure():return 'same native output',101 if state['pending'] else 1
    value,ms=run_condition(mode,enqueue,wait,measure)
    assert value=='same native output' and ms==expected_ms and not state['pending']
    assert state['waits']==int(mode!='standalone')


def test_failed_measurement_still_drains_only_the_started_communication():
    events=[]
    def failure():raise ValueError('operation failed')
    with pytest.raises(ValueError,match='operation failed'):
        run_condition('pending',lambda:events.append('enqueue'),lambda:events.append('drain'),failure)
    assert events==['enqueue','drain']


def test_unknown_condition_fails_before_launching_anything():
    def unexpected():raise AssertionError('No callback may run')
    with pytest.raises(ValueError,match='Unknown'):run_condition('unknown',unexpected,unexpected,unexpected)
