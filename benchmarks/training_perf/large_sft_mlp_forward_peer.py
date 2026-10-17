"""Share initial frozen MLP forward only; replay and all VJPs stay local."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_mlp_peer_delayed_receive as parent
except ImportError:
    import large_sft_mlp_peer_delayed_receive as parent

ROWS = 14336
TILE = 1024
FAILED_STATES = []
REPORTS = []
interval = FunctionType(parent.parent.interval.__code__,{**vars(parent.parent),'ROWS':ROWS},'interval')


def build(torch):
    selected = SimpleNamespace(**{**vars(parent.parent),'ROWS':ROWS,'interval':interval})
    factory = FunctionType(parent.build.__code__,{**vars(parent),'parent':selected},'build')
    original = factory(torch)
    class State(original):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.stats.update(first_forward_only=True,native_replay_calls=0)

        def forward(self,x,original,*,recompute):
            assert self.active is None and tuple(x.shape[:2]) == (1,self.tokens)
            if recompute:
                assert x.requires_grad
                self.stats['native_replay_calls'] += 1
                return original(x)
            assert not x.requires_grad and not torch.is_grad_enabled()
            version = x._version
            try:
                result = self.sender_forward(x,original,False)[0] if self.sender else self.helper_forward(x,original,False)
                assert x._version == version,'First-forward input mutated during transport'
                return result
            except BaseException:
                self.stats['failed'] = True
                FAILED_STATES.append(self)
                raise

        def close(self):
            assert not self.stats['failed'] and self.active is None
            self.cuda.synchronize();self.reap()
            assert not self.retired
            assert self.stats['forward_calls'] == self.stats['native_replay_calls'] == self.stats['completed_frames']
            assert self.stats['replay_calls'] == self.stats['backward_calls'] == 0
            self.stats['closed'] = True
    return State
