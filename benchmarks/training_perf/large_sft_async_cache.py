"""Pipeline unchanged root/O bytes on one explicitly joined CUDA copy stream."""
import inspect
import linecache
import textwrap
from contextlib import contextmanager
from types import FunctionType,MethodType,ModuleType

try:
    from . import large_sft_attention_output_cache as original
    from . import large_sft_pinned_arena as arena
    from . import large_sft_lossless_boundary as codec
except ImportError:
    import large_sft_attention_output_cache as original
    import large_sft_pinned_arena as arena
    import large_sft_lossless_boundary as codec

MANAGERS = {}


def identity(value):
    return (tuple(value.shape),tuple(value.stride()),value.storage_offset(),
        str(value.dtype),str(value.device),value.data_ptr(),value._version)


def async_store_source():
    source = textwrap.dedent(inspect.getsource(arena.PinnedArena.store))
    assert source.count('non_blocking=False') == 1
    changed = source.replace('non_blocking=False','non_blocking=True',1)
    assert changed.replace('non_blocking=True','non_blocking=False',1) == source
    return changed


_name = __file__+':async_slab_store'
_source = async_store_source()
linecache.cache[_name] = (len(_source),None,_source.splitlines(True),_name)
_namespace = dict(vars(arena))
exec(compile(_source,_name,'exec'),_namespace)
_copy = _namespace['store']


class AsyncArena(arena.PinnedArena):
    def __init__(self,torch,manager):
        super().__init__(torch)
        self.manager = manager

    def store(self,value):
        ready = self.torch.cuda.Event()
        ready.record(self.torch.cuda.current_stream())
        self.manager.events.append(ready)
        with self.torch.cuda.stream(self.manager.stream):
            self.manager.stream.wait_event(ready)
            result = _copy(self,value)
        value.record_stream(self.manager.stream)
        self.manager.D2H_calls += 1
        return result


class Manager:
    def __init__(self,torch,weights,index):
        self.torch,self.weights,self.index = torch,weights,index
        self.stream = torch.cuda.Stream(device=weights.backend.owner.device)
        self.events = []
        self.packers,self.prepared,self.roots,self.pending,self.identities = {},{},{},{},{}
        self.early_packs,self.completed_packs,self.prefetches,self.restores,self.D2H_calls = 0,0,0,0,0
        self.closed = False

    def register(self,row,pack):
        layer = row['layer']
        assert row['objective'] == self.index and layer not in self.packers
        self.packers[layer] = pack

    def start(self,layer,value):
        assert layer in self.packers and layer not in self.prepared
        self.identities[layer] = identity(value)
        saved = self.packers[layer](value)  # Original full root bit check.
        self.prepared[layer] = self.roots[layer] = saved
        self.early_packs += 1

    def complete(self,row,value):
        layer = row['layer']
        assert identity(value) == self.identities.pop(layer), 'Root changed between early copy and autograd save'
        saved = self.prepared.pop(layer)
        self.packers.pop(layer)
        self.completed_packs += 1
        if layer == 59:self.prefetch(59)
        return saved

    def prefetch(self,layer):
        assert layer in self.roots and layer not in self.pending
        device,pieces,metadata = self.roots[layer]
        with self.torch.cuda.stream(self.stream):
            packed = arena.load(self.torch,pieces,device)
            ready = self.torch.cuda.Event()
            ready.record(self.stream)
        self.events.append(ready)
        self.pending[layer] = packed,ready
        self.prefetches += 1

    def consume(self,row):
        layer = row['layer']
        packed,ready = self.pending.pop(layer)
        current = self.torch.cuda.current_stream()
        current.wait_event(ready)
        packed.record_stream(current)
        self.roots.pop(layer)
        self.restores += 1
        return packed

    def finish(self):
        assert self.early_packs == self.completed_packs == self.prefetches == self.restores == 60
        assert not any((self.packers,self.prepared,self.roots,self.pending,self.identities))
        self.stream.synchronize()
        assert all(e.query() for e in self.events)
        self.closed = True

    def report(self):
        return dict(objective=self.index,early_packs=self.early_packs,completed_packs=self.completed_packs,
            root_prefetches=self.prefetches,root_restores=self.restores,D2H_calls=self.D2H_calls,
            retained_dependency_events=len(self.events),copy_stream_joined=self.closed,
            pending_roots=len(self.pending),unsaved_roots=len(self.prepared))


class Cache(original.Cache):
    def __init__(self,torch,weights,plan):
        super().__init__(torch,weights,plan)
        assert self.objective not in MANAGERS
        self.manager = MANAGERS[self.objective] = Manager(torch,weights,self.objective)
        self.pool = AsyncArena(torch,self.manager)
        self.pending_O = {}

    def prepare(self,layer):
        assert layer not in self.pending_O
        kind,value = self.entries[layer]
        if kind == 'gpu':
            self.pending_O[layer] = value,None
            return
        pieces,metadata = value
        with self.torch.cuda.stream(self.manager.stream):
            packed = arena.load(self.torch,pieces,self.weights.backend.owner.device)
            value = codec.decode(self.torch,packed,metadata)
            ready = self.torch.cuda.Event()
            ready.record(self.manager.stream)
        self.manager.events.append(ready)
        self.pending_O[layer] = value,ready

    def take(self,layer):
        value,ready = self.pending_O.pop(layer)
        kind,_ = self.entries.pop(layer)
        if kind == 'gpu':self.gpu_bytes -= value.numel()*value.element_size()
        current = self.torch.cuda.current_stream()
        if ready is not None:current.wait_event(ready)
        value.record_stream(current)
        return value

    def finish(self):
        assert not self.pending_O
        assert self.manager.D2H_calls == 60+self.stats['CPU_layers']
        self.manager.finish()
        super().finish()
        self.stats['async_pipeline'] = self.manager.report()


@contextmanager
def root_layers(policy,weights,manager):
    restores = []
    for index,layer in enumerate(policy.text_model.layers):
        old = layer.forward
        def forward(_module,*args,_index=index,_old=old,**kwargs):
            if weights.cursor.stage == 'forward':
                hidden = args[0] if args else kwargs['hidden_states']
                manager.start(_index,hidden)
            elif weights.cursor.stage == 'recompute' and _index > 0:
                manager.prefetch(_index-1)
            return _old(*args,**kwargs)
        replacement = MethodType(forward,layer)
        layer.forward = replacement
        restores.append((layer,old,replacement))
    try:yield
    finally:
        if not weights.failed:
            for layer,old,replacement in reversed(restores):
                assert layer.forward is replacement
                layer.forward = old


def build(root_parent):
    module = ModuleType('large_sft_async_cache_scope')
    module.__dict__.update(vars(original),Cache=Cache,_root_layers=root_layers)
    source = inspect.getsource(original.binding.__wrapped__)
    before = '            try:return _original(*args,**kwargs)\n'
    after = '            if state.stage == "recompute":state.prepare(_index)\n'+before
    assert source.count(before) == 1
    source = source.replace(before,after,1)
    before = '        yield state.stats\n'
    after = '        with _root_layers(policy,weights,state.manager):\n            yield state.stats\n'
    assert source.count(before) == 1
    source = source.replace(before,after,1)
    name = __file__+':scope'
    linecache.cache[name] = (len(source),None,source.splitlines(True),name)
    exec(compile(source,name,'exec'),module.__dict__)
    module.wrap_provider = FunctionType(original.wrap_provider.__code__,module.__dict__,'wrap_provider')

    def store(torch,encoded,row):
        index = row['objective']
        if index not in root_parent.POOLS:
            root_parent.POOLS[index] = AsyncArena(torch,MANAGERS[index])
            root_parent.RESTORED[index] = []
        return root_parent.POOLS[index].store(encoded)
    def restore(torch,pieces,device,row):
        index = row['objective']
        result = MANAGERS[index].consume(row)
        root_parent.RESTORED[index].append(row['layer'])
        assert len(root_parent.RESTORED[index]) <= 60
        if len(root_parent.RESTORED[index]) == 60:
            assert root_parent.RESTORED[index] == list(reversed(range(60)))
            root_parent.POOLS[index].release()
        return result
    source = inspect.getsource(root_parent.boundary.__wrapped__)
    before = '    with torch.autograd.graph.saved_tensors_hooks(pack,unpack):\n'
    after = '''    manager = _managers[row['objective']]
    manager.register(row,pack)
    def completed_pack(value):return manager.complete(row,value)
    with torch.autograd.graph.saved_tensors_hooks(completed_pack,unpack):
'''
    assert source.count(before) == 1
    source = source.replace(before,after,1)
    namespace = {**root_parent.boundary.__wrapped__.__globals__,'_store':store,'_restore':restore,'_managers':MANAGERS}
    name = __file__+':root_boundary'
    linecache.cache[name] = (len(source),None,source.splitlines(True),name)
    exec(compile(source,name,'exec'),namespace)
    module.boundary = namespace['boundary']
    def scheduler(retained):
        selected = root_parent.scheduler(retained)
        old = selected.checkpoint_function
        function = FunctionType(old.__code__,{**old.__globals__,'_compressed_boundary':module.boundary},
            old.__name__,old.__defaults__,old.__closure__)
        function.__kwdefaults__ = old.__kwdefaults__
        selected.checkpoint_function = function
        return selected
    module.scheduler = scheduler
    return module
