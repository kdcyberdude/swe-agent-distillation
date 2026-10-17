"""Keep the initial frozen MLP forward native; share only replay and its VJP."""
try:
    from . import large_sft_mlp_peer_delayed_receive as parent
except ImportError:
    import large_sft_mlp_peer_delayed_receive as parent

ROWS,TILE = parent.ROWS,parent.TILE
REPORTS,FAILED_STATES = parent.REPORTS,parent.FAILED_STATES
interval,binding = parent.interval,parent.binding


def build(torch):
    class State(parent.build(torch)):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.stats.update(initial_forward_native=True,native_forward_calls=0,transport_retire_fences=0)

        def complete(self,frame):
            super().complete(frame)
            # Slice views can retain whole natural-document input/gradient
            # storage. Retire them before the following attention VJP peaks.
            event = frame['event']
            if not event.query():event.synchronize()
            assert event.query()
            frame['references'].clear()
            frame['works'].clear()
            self.reap()
            self.stats['transport_retire_fences'] += 1

        def forward(self,x,original,*,recompute):
            if recompute:return super().forward(x,original,recompute=True)
            assert not torch.is_grad_enabled() and not x.requires_grad
            version = x._version
            try:
                result = original(x)
                assert x._version == version, 'Native first-forward input mutated'
                self.stats['native_forward_calls'] += 1
                return result
            except BaseException:
                self.stats['failed'] = True
                FAILED_STATES.append(self)
                raise

        def close(self):
            assert self.active is None
            self.cuda.synchronize()
            self.reap()
            assert not self.retired and self.stats['forward_calls'] == 0
            assert self.stats['native_forward_calls'] == self.stats['replay_calls'] == self.stats['backward_calls'] == self.stats['completed_frames']
            assert self.stats['transport_retire_fences'] == self.stats['completed_frames']
            self.stats['closed'] = True
    return State
