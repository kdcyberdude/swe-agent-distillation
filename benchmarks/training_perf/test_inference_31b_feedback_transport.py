import pytest

from inference_31b_feedback_transport import finish_cpu


@pytest.mark.parametrize('fault',[None,'wait','copy'])
def test_CPU_work_finishes_before_copy_and_GPU_copy_is_drained_on_error(fault):
    events=[]
    class Work:
        def __init__(self,index):self.index=index
        def wait(self):
            events.append(('wait',self.index))
            if fault=='wait' and self.index==1:raise RuntimeError('CPU transport failure')
    def copy():
        events.append('copy')
        if fault=='copy':raise RuntimeError('GPU copy failure')
    def drain():events.append('drain')
    if fault:
        with pytest.raises(RuntimeError):finish_cpu([Work(0),Work(1)],copy,drain)
    else:finish_cpu([Work(0),Work(1)],copy,drain)
    assert events==[('wait',0),('wait',1)]+([] if fault=='wait' else ['copy','drain'])
