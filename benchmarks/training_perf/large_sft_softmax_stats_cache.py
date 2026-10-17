"""Per-objective ownership and immutable native softmax-statistics storage."""
from contextlib import contextmanager


def admitted(start,length):
    end = start+length
    return 12288 <= end <= 32768 and end % 4 == 0


def identity(value):
    return (tuple(value.shape),tuple(value.stride()),value.storage_offset(),value.dtype,
        str(value.device),value.data_ptr(),value._version)


def planes(total):
    return sum(admitted(start,min(256,total-start)) for start in range(0,total,256))


class State:
    def __init__(self,torch,cursor,total,owned_heads,peer_total):
        assert tuple(owned_heads) in ((0,1,2,3),(1,2,3))
        self.torch,self.cursor,self.total = torch,cursor,total
        self.owned_heads,self.peer_total = tuple(owned_heads),peer_total
        self.values,self.forward_calls = {},{}
        self.context = None
        self.stored = self.consumed = self.duplicates = self.peer_fallbacks = 0
        self.bytes = self.peak_bytes = 0

    def export(self,statistics,start,length):
        assert admitted(start,length) and start+length <= self.total
        phase,layer = self.cursor.window
        assert phase in ('forward','backward') and layer % 6 == 5
        assert statistics.dtype == self.torch.float32 and not statistics.requires_grad
        assert statistics.is_contiguous() and tuple(statistics.shape) == (8*length,2)
        index = self.forward_calls.get((phase,layer),0)
        self.forward_calls[phase,layer] = index+1
        head = index % 4
        if head not in self.owned_heads:return
        key = layer,head,start,length
        if phase == 'forward':
            assert key not in self.values,'Duplicate original-forward statistics'
            self.values[key] = statistics,identity(statistics)
            self.stored += 1
            self.bytes += statistics.numel()*statistics.element_size()
            self.peak_bytes = max(self.peak_bytes,self.bytes)
        else:
            original,stamp = self.values[key]
            assert identity(original) == stamp
            assert self.torch.equal(original.view(self.torch.int32),statistics.view(self.torch.int32)), 'Warm replay softmax statistics differ'
            self.duplicates += 1

    @contextmanager
    def compute(self,total,kv_heads):
        assert self.context is None
        phase,_ = self.cursor.window
        assert phase == 'backward'
        remote = total != self.total
        if remote:
            assert total == self.peer_total and kv_heads == 1
        else:
            assert tuple(range(4-kv_heads,4)) == self.owned_heads
        context = dict(total=total,kv_heads=kv_heads,remote=remote,calls=0)
        self.context = context
        yield
        assert context['calls'] == planes(total)*kv_heads,'Incomplete global probability visitation'
        self.context = None

    def take(self,start,length):
        context = self.context
        assert context is not None and admitted(start,length)
        assert start+length <= context['total']
        first = context['kv_heads']-1-context['calls'] % context['kv_heads']
        context['calls'] += 1
        if context['remote']:
            self.peer_fallbacks += 1
            return None
        phase,layer = self.cursor.window
        assert phase == 'backward'
        head = first+4-context['kv_heads']
        key = layer,head,start,length
        statistics,stamp = self.values[key]
        assert identity(statistics) == stamp,'Cached softmax statistics changed'
        self.values.pop(key)
        self.bytes -= statistics.numel()*statistics.element_size()
        self.consumed += 1
        return statistics

    def finish(self):
        assert not self.values and self.context is None and self.bytes == 0
        assert self.stored == self.consumed > 0
        assert all(count % 4 == 0 for count in self.forward_calls.values())

    def report(self):
        return dict(stored=self.stored,consumed=self.consumed,warm_duplicates=self.duplicates,
            remote_probability_fallbacks=self.peer_fallbacks,peak_statistics_bytes=self.peak_bytes,
            remaining_entries=len(self.values),remaining_bytes=self.bytes)
