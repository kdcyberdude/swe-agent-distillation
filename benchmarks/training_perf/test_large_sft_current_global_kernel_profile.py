from benchmarks.training_perf import large_sft_current_global_kernel_profile as candidate


class Core:
    def __init__(self):self.ready=False;self.events=[]
    def forward(self,q,k,v,window):
        assert not self.ready and window is None
        self.ready=True;self.events.append('forward');return 'Y'
    def vjp(self,q,k,v,incoming,window):
        assert self.ready and window is None
        self.ready=False;self.events.append('vjp');return 'gQ','gK','gV'


def test_repeated_forward_consumes_previous_statistics_outside_measurement():
    core=Core();calls=candidate.Calls(core,(1,2,3,4))
    for _ in range(3):
        calls.prepare('forward');before=len(core.events)
        assert calls.call('forward')=='Y'
        assert core.events[before:]==['forward']
    assert calls.ready and calls.preparation_vjp==2 and calls.preparation_forward==0


def test_repeated_vjp_seeds_fresh_statistics_outside_measurement_and_leaves_none():
    core=Core();calls=candidate.Calls(core,(1,2,3,4))
    calls.call('forward')
    for _ in range(3):
        calls.prepare('vjp');before=len(core.events)
        assert calls.call('vjp')==('gQ','gK','gV')
        assert core.events[before:]==['vjp']
    assert not calls.ready and not core.ready and calls.preparation_forward==2
