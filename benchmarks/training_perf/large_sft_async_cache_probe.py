"""Actual eight-root cross-stream copy/lifetime gate before model admission."""
from types import FunctionType,SimpleNamespace
from pathlib import Path
import sys

try:
    from . import large_sft_pinned_arena_probe as parent
    from . import large_sft_async_cache as pipeline
except ImportError:
    import large_sft_pinned_arena_probe as parent
    import large_sft_async_cache as pipeline

MANAGERS = []


def pool(torch):
    weights = SimpleNamespace(backend=SimpleNamespace(owner=SimpleNamespace(device=torch.device('cuda',0))))
    manager = pipeline.Manager(torch,weights,len(MANAGERS))
    MANAGERS.append(manager)
    return pipeline.AsyncArena(torch,manager)


def load(torch,pieces,device):
    manager = MANAGERS[-1]
    with torch.cuda.stream(manager.stream):
        value = parent.arena.load(torch,pieces,device)
        ready = torch.cuda.Event()
        ready.record(manager.stream)
    manager.events.append(ready)
    current = torch.cuda.current_stream()
    current.wait_event(ready)
    value.record_stream(current)
    return value


if __name__ == '__main__':
    proxy = SimpleNamespace(**{**vars(parent.arena),'PinnedArena':pool,'load':load})
    main = FunctionType(parent.main.__code__,{**vars(parent),'arena':proxy},'main')
    main()
    output = Path(sys.argv[sys.argv.index('--output')+1])/'result.json'
    result = parent.base.read(output)
    assert len(MANAGERS) == 3
    for manager in MANAGERS:
        manager.stream.synchronize()
        assert manager.D2H_calls == 8 and len(manager.events) == 16
        assert all(event.query() for event in manager.events)
    result['asynchronous_dependency_gates'] = dict(trials=3,distinct_roots_per_trial=8,
        producer_ready_events=True,source_recorded_on_copy_stream=True,
        copied_buffer_recorded_on_consumer_stream=True,all_copy_streams_joined=True,
        every_retained_event_completed=True)
    parent.base.write(output,result)
