"""Bounded native-arithmetic CUDA graph experiment on the group1 worker.

Retain the exact MLP graphs and CPU group roots. Offload the tied head on
4090s to make room for attention replay pools. Release graph pools before
restoring that head, including on scope failure. Full-update fit, speed and
adapter/Adam identity still require independent GPU evidence.
"""
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_group1_run as parent
    from . import large_sft_graph_forward as graph
except ImportError:
    import large_sft_group1_run as parent
    import large_sft_graph_forward as graph

base = parent.base
storage = parent.group2.parent.storage
ALLOCATOR = {str(i):(28 if i in (0,1,5) else 23)*2**30 for i in range(6)}


def release(torch,replay):
    if replay.graph is not None:
        torch.cuda.synchronize()
        replay.graph.reset()
    replay.inputs = replay.outputs = replay.graph = replay.geometry = None
    replay.stats['released'] = True


def provider(registry):
    def create(torch,*,enabled=False):
        core = graph.create(torch,enabled=enabled)
        backward = inspect.getclosurevars(core.vjp).nonlocals['replay']
        forwards = inspect.getclosurevars(core.forward).nonlocals['engines']
        registry.append((torch,core,backward,forwards))
        return core
    return SimpleNamespace(**{**vars(graph),'create':create})


def head_binding(registry):
    @contextmanager
    def binding(policy,torch,ids,*,rank):
        with storage.head_binding(policy,torch,ids,rank=rank) as context:
            try:
                yield context
            finally:
                for engine_torch,core,backward,forwards in registry:
                    release(engine_torch,backward)
                    for replay,_placeholder in forwards.values():
                        release(engine_torch,replay)
                    # Drop the forward placeholder tensors as well as graphs.
                    forwards.clear()
                    context['stats']['attention_CUDA_graphs'] = dict(
                        backward=core.graph_stats,forward=core.forward_graph_stats,
                        released_before_head_restore=True)
                registry.clear()
                torch.cuda.empty_cache()
    return binding


_group2_make = parent.specialize(parent.group2.make_run, [
    ("'expand_transport_bound':lambda value:value,'head_binding':group2.head_binding",
     "'expand_transport_bound':parent.storage.expand_transport_bound,'head_binding':_graph_head_binding",1)])


def make_run(plan,bridge,ignored,profile=None):
    registry = []
    group2 = SimpleNamespace(**{**vars(parent.group2),'make_run':_group2_make,
                               '_graph_head_binding':head_binding(registry)})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'group2':group2},
                            'make_run',parent.make_run.__defaults__)
    return function(plan,bridge,provider(registry),profile)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    function(plan,output)
    rank = int(os.environ['LOCAL_RANK'])
    stats = base.read(output/f'rank{rank}.head-storage.json')
    graphs = stats['attention_CUDA_graphs']
    assert graphs['released_before_head_restore'] and graphs['backward']['captures'] == 1
    assert graphs['backward']['released']
    assert all(row['captures'] == 1 and row['released'] for row in graphs['forward'].values())
    base.write(output/f'rank{rank}.attention-graphs.json',graphs)


def validate_plan(plan):
    parent.validate_plan({**plan,'head_offload_4090':False,
        'cost':{**plan['cost'],'allocator_bytes':{str(i):22*2**30 for i in range(6)}}})
    assert plan['attention_CUDA_graphs'] is True and plan['head_offload_4090'] is True
    assert plan['cost']['allocator_bytes'] == ALLOCATOR
    assert plan['mode'] == 'pilot' and plan['updates'] <= 2
    return plan


if __name__ == '__main__':
    main = FunctionType(parent.group2.main.__code__,{**vars(parent.group2),
        'rank_main':rank_main,'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
