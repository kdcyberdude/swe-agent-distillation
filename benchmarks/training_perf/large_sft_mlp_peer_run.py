"""Bounded numerical/performance pilot of whole frozen MLP work sharing."""
from contextlib import contextmanager
import inspect
import os
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_async_cache_run as parent
    from . import large_sft_mlp_peer as peer
except ImportError:
    import large_sft_async_cache_run as parent
    import large_sft_mlp_peer as peer

base = parent.base
cache_run = parent.parent
fusion = cache_run.native_fusion
group1 = cache_run.group1
COMM = []


def redistribute(work,rank):
    sign = -1 if rank in (2,3,4) else 1
    moved = peer.ROWS*3*2*5376*21504
    assert set(work) == set(range(60))
    return {key:[forward+sign*moved,backward+sign*moved]
        for key,(forward,backward) in work.items()}


def factory(plan):
    provider = cache_run.composed.factory(plan)
    def create(torch,*,enabled=False):
        core = provider.create(torch,enabled=enabled)
        values = inspect.getclosurevars(core.vjp).nonlocals
        required = {k:values[k] for k in ('rank','peer','sender','group')}
        assert (required['rank'],required['peer']) in ((2,0),(0,2),(3,1),(1,3),(4,5),(5,4))
        assert required['sender'] == (required['rank'] in (2,3,4))
        assert not COMM
        COMM.append(required)
        return core
    return parent.cache.wrap_provider(SimpleNamespace(**{**vars(provider),'create':create}))


def make_run(*args):
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'factory':factory},
        'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    original_mlp = group1.mlp_binding
    original_configure = fusion.configure_large
    original_render = fusion.render_factory
    original_rank = cache_run.composed.rank_main
    @contextmanager
    def mlp_binding(policy,torch,weights,*,enabled=False):
        with original_mlp(policy,torch,weights,enabled=enabled) as stats:
            assert len(COMM) == 1
            arguments = COMM[0]
            state = peer.build(torch)(**arguments,
                tokens=plan['operation']['actual_tokens'][arguments['rank']],
                peer_tokens=plan['operation']['actual_tokens'][arguments['peer']])
            with peer.binding(policy,torch,weights,state):yield stats
    def configure_large(self,*args,**kwargs):
        original_configure(self,*args,**kwargs)
        before = self.prepared_work
        self.prepared_work = redistribute(before,self.rank)
        base.write(self.output/f'rank{self.rank}.MLP-peer-useful-work.json',dict(
            rank=self.rank,before=before,after=self.prepared_work,
            forward_moved_per_layer=peer.ROWS*3*2*5376*21504,
            backward_moved_per_layer=peer.ROWS*3*2*5376*21504,
            extra_replay_useful_FLOPs=0,all_document_rows_and_loss_weighting_preserved=True))
    def render_factory(*args,**kwargs):
        source,seams = original_render(*args,**kwargs)
        before = "'Prospective first-gradient5percent gate'"
        after = '''f'Prospective first-gradient5percent gate: actual={norm},expected={plan["first_gradient_reference"]}' '''.strip()
        assert sum(value.count(before) for _,value,_ in seams) == 1
        return source,[(old,new.replace(before,after),count) for old,new,count in seams]
    group1.mlp_binding = mlp_binding
    selected_rank = FunctionType(original_rank.__code__,
        {**original_rank.__globals__,'configure_large':configure_large},'rank_main')
    cache_run.composed.rank_main = selected_rank
    fusion.render_factory = render_factory
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert len(peer.REPORTS) == 3 and all(row['closed'] and not row['failed'] for row in peer.REPORTS)
        assert all(row['forward_calls'] == row['replay_calls'] == row['backward_calls'] == 60 for row in peer.REPORTS)
        return result
    finally:
        assert group1.mlp_binding is mlp_binding and cache_run.composed.rank_main is selected_rank
        assert fusion.render_factory is render_factory
        group1.mlp_binding = original_mlp
        cache_run.composed.rank_main = original_rank
        fusion.render_factory = original_render
        base.write(output/f'rank{os.environ["LOCAL_RANK"]}.MLP-peer.json',peer.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['whole_frozen_MLP_peer_rows'] == peer.ROWS == 6144
    record = plan['MLP_peer_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] and admission['all108_fixed_FP64_gates_passed']
    assert admission['mean_whole_stage_speedup'] > 1.05
    source = os.path.abspath(peer.__file__)
    assert admission['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
    return plan


if __name__ == '__main__':
    group2 = group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
