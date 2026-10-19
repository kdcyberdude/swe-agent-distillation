"""Prefetch the next one-layer raw gather into an existing retired slot.

Keep the original gather, ready-byte validation, leases, drains and retirement.
Only launch timing changes; a pending slot is adopted at its original window.
"""
from contextlib import contextmanager
from types import MethodType

REPORTS = []


def identity(value):
    return (tuple(value.shape),tuple(value.stride()),value.storage_offset(),value.dtype,
        str(value.device),value.data_ptr(),value._version)


class Prefetch:
    def __init__(self,torch,weights):
        self.torch,self.weights,self.backend = torch,weights,weights.backend
        self.stream = torch.cuda.Stream(device=weights.backend.owner.device)
        self.pending = None
        self.seen = set()
        self.events = []
        self.original = {name:getattr(self.backend,name) for name in ('check_input','gather','make_ready')}
        self.enter = weights.enter_layer
        self.row = dict(objective=len(REPORTS),launched=0,adopted=0,cold_gathers=0,
            skipped_same_slot_boundaries=0,closed=False,failed=False)
        REPORTS.append(self.row)

    def matches(self,row):
        return self.pending is not None and all(row[k] == self.pending['row'][k]
            for k in ('epoch','layer','slot'))

    def check_input(self,row):
        if self.pending is None:return self.original['check_input'](row)
        assert self.matches(row), 'Prefetched raw window differs from actual cursor'
        value,stamp = self.backend.canonical[row['layer']]
        slot = self.backend.buffers[row['slot']]
        assert identity(value) == stamp and slot['state'] == 'INFLIGHT'
        assert identity(slot['value']) == slot['stamp']

    def gather(self,row):
        if self.pending is None:
            self.row['cold_gathers'] += 1
            return self.original['gather'](row)
        assert self.matches(row)
        row['output'] = self.pending['row']['output']

    def make_ready(self,row):
        if self.pending is not None:
            assert self.matches(row)
            self.torch.cuda.current_stream().wait_event(self.pending['ready'])
        result = self.original['make_ready'](row)
        if self.pending is not None:
            assert self.pending['ready'].query(), 'Original readiness sync did not join prefetched gather'
            self.pending = None
            self.row['adopted'] += 1
        return result

    def enter_layer(self,layer):
        result = self.enter(layer)
        if self.weights.epoch in self.seen:return result
        self.seen.add(self.weights.epoch)
        assert self.pending is None and len(self.weights.rows) == 1
        cursor = self.weights.cursor
        if cursor.index+1 == len(cursor.windows):return result
        phase,next_layer = cursor.windows[cursor.index+1]
        assert phase in ('forward','backward')
        slot = next_layer % 4
        if slot == self.weights.rows[layer]['slot']:
            assert cursor.window == ('forward',59) and (phase,next_layer) == ('backward',59)
            self.row['skipped_same_slot_boundaries'] += 1
            return result
        row = dict(layer=next_layer,slot=slot,epoch=self.weights.epoch+1,
            input_ready=False,consumers_complete=False,storage_retired=False)
        producer = self.torch.cuda.Event()
        producer.record(self.torch.cuda.current_stream())
        with self.torch.cuda.stream(self.stream):
            self.stream.wait_event(producer)
            self.original['gather'](row)
            ready = self.torch.cuda.Event()
            ready.record(self.stream)
        row['output'].record_stream(self.stream)
        self.events.extend((producer,ready))
        self.pending = dict(row=row,ready=ready)
        self.row['launched'] += 1
        return result

    def finish(self):
        assert self.pending is None and len(self.seen) == 120
        assert self.row['launched'] == self.row['adopted'] == 118
        assert self.row['cold_gathers'] == 2 and self.row['skipped_same_slot_boundaries'] == 1
        self.stream.synchronize()
        assert all(e.query() for e in self.events)


@contextmanager
def scope(torch,weights):
    state = Prefetch(torch,weights)
    replacements = {}
    for name in state.original:
        def method(_backend,*args,_name=name):return getattr(state,_name)(*args)
        replacement = MethodType(method,weights.backend)
        setattr(weights.backend,name,replacement)
        replacements[name] = replacement
    def enter(_weights,layer):return state.enter_layer(layer)
    replacement_enter = MethodType(enter,weights)
    weights.enter_layer = replacement_enter
    try:
        yield state.row
        state.finish()
        assert weights.enter_layer is replacement_enter
        for name,original in state.original.items():
            assert getattr(weights.backend,name) is replacements[name]
            setattr(weights.backend,name,original)
        weights.enter_layer = state.enter
        state.row['closed'] = True
    finally:state.row['failed'] = not state.row['closed']
