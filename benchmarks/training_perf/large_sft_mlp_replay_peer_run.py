"""Bounded native-first/replay-sharing pilot on the exact single-pass P/dS path."""
from contextlib import contextmanager
import inspect
import linecache
import os
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_persistent_score_delta_run as parent
    from . import large_sft_mlp_replay_peer as peer
    from . import large_sft_mlp_peer_run as transport
except ImportError:
    import large_sft_persistent_score_delta_run as parent
    import large_sft_mlp_replay_peer as peer
    import large_sft_mlp_peer_run as transport

base = parent.base
paired = parent.parent.mlp
COMM = []


def redistribute(work,rank):
    assert set(work) == set(range(60))
    sign = -1 if rank in (2,3,4) else 1
    moved = peer.ROWS*3*2*5376*21504
    return {key:[forward,backward+sign*moved] for key,(forward,backward) in work.items()}


def compile_inverse(function,seams,namespace,label):
    original = inspect.getsource(function)
    changed = original
    for before,after,count in seams:
        assert changed.count(before) == count
        changed = changed.replace(before,after)
    inverse = changed
    for before,after,_ in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original
    filename = __file__+':'+label
    linecache.cache[filename] = (len(changed),None,changed.splitlines(True),filename)
    exec(compile(changed,filename,'exec'),namespace)
    return namespace[function.__name__]


def paired_binding():
    # Natural full documents are unchanged. A shared suffix leaves a468-row
    # local tail, for which split(empty) must not launch a zero-row GEMM.
    forward = compile_inverse(paired.forward,[
        ('    for part in inputs[:,:full].split(2048,dim=-2):\n',
         '    for start in range(0,full,2048):\n        part = inputs[:,start:start+2048]\n',1)],
        dict(vars(paired)),'partial_forward')
    return compile_inverse(paired.binding.__wrapped__,[
        ('120*count','60*(2*count-_rows//2048)',2),
        ('180*count','180*(count-_rows//2048)',2)],
        {**vars(paired),'forward':forward,'_rows':peer.ROWS},'paired_replay_counts')


@contextmanager
def scoped(plan):
    score = parent.parent.parent
    original_factory = score.factory
    def factory(plan):
        provider = original_factory(plan)
        def create(torch,*,enabled=False):
            core = provider.create(torch,enabled=enabled)
            values = inspect.getclosurevars(core.vjp).nonlocals
            required = {k:values[k] for k in ('rank','peer','sender','group')}
            assert (required['rank'],required['peer']) in ((2,0),(0,2),(3,1),(1,3),(4,5),(5,4))
            assert required['sender'] == (required['rank'] in (2,3,4)) and not COMM
            COMM.append(required)
            return core
        return SimpleNamespace(**{**vars(provider),'create':create})
    original_make = score.make_run
    replacement_make = FunctionType(original_make.__code__,{**original_make.__globals__,'factory':factory},
        original_make.__name__,original_make.__defaults__,original_make.__closure__)
    original_binding = paired.binding
    selected = paired_binding()
    @contextmanager
    def binding(policy,torch,weights,current_plan):
        with selected(policy,torch,weights,current_plan) as stats:
            assert len(COMM) == 1
            arguments = COMM[0]
            state = peer.build(torch)(**arguments,
                tokens=plan['operation']['actual_tokens'][arguments['rank']],
                peer_tokens=plan['operation']['actual_tokens'][arguments['peer']])
            with peer.binding(policy,torch,weights,state):yield stats
    composed = transport.cache_run.composed
    original_rank = composed.rank_main
    original_configure = original_rank.__globals__['configure_large']
    def configure_large(self,*args,**kwargs):
        original_configure(self,*args,**kwargs)
        before = self.prepared_work
        self.prepared_work = redistribute(before,self.rank)
        base.write(self.output/f'rank{self.rank}.MLP-replay-useful-work.json',dict(
            rank=self.rank,before=before,after=self.prepared_work,forward_moved_per_layer=0,
            backward_moved_per_layer=peer.ROWS*3*2*5376*21504,extra_replay_useful_FLOPs=0,
            all_document_rows_and_loss_weighting_preserved=True))
    replacement_rank = FunctionType(original_rank.__code__,
        {**original_rank.__globals__,'configure_large':configure_large},'rank_main')
    score.make_run,paired.binding,composed.rank_main = replacement_make,binding,replacement_rank
    try:yield
    finally:
        assert score.make_run is replacement_make and paired.binding is binding and composed.rank_main is replacement_rank
        score.make_run,paired.binding,composed.rank_main = original_make,original_binding,original_rank


def rank_main(plan,output):
    try:
        with scoped(plan):result = parent.rank_main(plan,output)
        assert len(peer.REPORTS) == 3 and all(row['closed'] and not row['failed'] for row in peer.REPORTS)
        assert all(row['forward_calls'] == 0 and row['native_forward_calls'] == row['replay_calls'] == row['backward_calls'] == 60 for row in peer.REPORTS)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.MLP-replay-peer.json',peer.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['initial_MLP_forward_native'] is True and plan['MLP_replay_peer_rows'] == peer.ROWS == 6144
    record = plan['MLP_replay_peer_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] and admission['all108_fixed_FP64_gates_passed']
    assert admission['all_initial_Y_bytes_native'] and admission['mean_whole_stage_speedup'] > 1.05
    source = os.path.abspath(peer.__file__)
    assert admission['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
    return plan


if __name__ == '__main__':
    group2 = paired.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
