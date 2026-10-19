"""Exact joint norm-statistics pilot on the native GELU product control."""
from contextlib import contextmanager
import os
from types import FunctionType

try:
    from . import large_sft_native_gelu_product_run as parent
    from . import large_sft_native_norm_stats as candidate
except ImportError:
    import large_sft_native_gelu_product_run as parent
    import large_sft_native_norm_stats as candidate

base = parent.base
native = candidate.parent
REPORTS = []


@contextmanager
def scoped(plan):
    assert plan['norm_native_reductions'] is True, 'This kernel replaces the Torch-reduction provider only'
    original = native.binding
    @contextmanager
    def binding(policy,torch,owner,*,enabled=False):
        assert enabled is True
        backend=candidate.bind(torch,plan['native_norm_stats_build_directory'])
        def current():
            index=len(parent.REPORTS)-1
            assert 0<=index<3
            if len(REPORTS)==index:
                REPORTS.append(dict(objective=index,calls=0,statistics_calls=0,warm_rows_checked=0,
                    warm_statistics_calls_checked=0,geometry={},closed=False))
            assert index<len(REPORTS)
            return REPORTS[index]
        def statistics(x,g,w):
            row=current()
            r,dr=backend.stats(x,g,w)
            row['statistics_calls']+=1
            key=f'D{x.shape[-1]}-weighted{int(w is not None)}'
            row['geometry'][key]=row['geometry'].get(key,0)+x.numel()//x.shape[-1]
            if row['objective']==0:
                # One head at a time bounds the independent FP32 oracle's live
                # storage. Its row-local native reduction tree is unchanged.
                values=x.unsqueeze(1) if x.ndim==3 else x
                gradients=g.unsqueeze(1) if g.ndim==3 else g
                expected_r=r.unsqueeze(1) if r.ndim==3 else r
                expected_dr=dr.unsqueeze(1) if dr.ndim==3 else dr
                for head in range(values.shape[1]):
                    part=values[:,head:head+1].float()
                    go=gradients[:,head:head+1]
                    gradient=(go*w).float() if w is not None else go.float()
                    nr=torch.rsqrt(part.square().mean(-1,keepdim=True)+1e-6)
                    nd=(gradient*part).sum(-1,keepdim=True)
                    assert torch.equal(nr.view(torch.int32),expected_r[:,head:head+1].view(torch.int32)), 'Warm native norm R bytes differ'
                    assert torch.equal(nd.view(torch.int32),expected_dr[:,head:head+1].view(torch.int32)), 'Warm native norm dr bytes differ'
                    row['warm_rows_checked']+=part.numel()//part.shape[-1]
                row['warm_statistics_calls_checked']+=1
            return r,dr
        selected=candidate.create_vjp(statistics)
        def vjp(*args):
            result=selected(*args)
            current()['calls']+=1
            return result
        create=FunctionType(native.create.__code__,{**native.create.__globals__,'vjp':vjp},'create')
        create.__kwdefaults__=dict(native.create.__kwdefaults__)
        local=FunctionType(original.__code__,{**original.__globals__,'create':create},'binding')
        local.__kwdefaults__=dict(original.__kwdefaults__)
        with local(policy,torch,owner,enabled=enabled) as result:yield result
        assert len(REPORTS)==3
        for row in REPORTS:
            assert row['calls']>0 and row['statistics_calls']>=row['calls']
            assert row['warm_statistics_calls_checked']==(row['statistics_calls'] if row['objective']==0 else 0)
            assert row['warm_rows_checked']==(sum(row['geometry'].values()) if row['objective']==0 else 0)
            row['closed']=True
    native.binding=binding
    try:yield
    finally:
        assert native.binding is binding
        native.binding=original


def rank_main(plan,output):
    try:
        with scoped(plan):result=parent.rank_main(plan,output)
        assert len(REPORTS)==3 and all(r['closed'] for r in REPORTS)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.native-norm-stats.json',REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['norm_native_reductions'] is True, 'Current fused-Triton control is a different provider'
    assert plan['native_norm_stats_all_actual_warm_bytes'] is True
    record=plan['native_norm_stats_operation_admission']
    assert base.sha(record['path'])==record['sha256']
    admission=base.read(record['path'])
    assert admission['admitted'] and admission['all150_native_bytes_and_fixed_FP64_gates']
    assert admission['all10_large_geometry_native_VJP_bytes'] and admission['minimum_speedup']>2
    path=os.path.abspath(candidate.__file__)
    assert admission['source_sha256'][path]==plan['source_sha256'][path]==base.sha(path)
    for row in admission['records']:
        for field in ('result','receipt','binary'):
            assert base.sha(row[field]['path'])==row[field]['sha256']
        receipt=base.read(row['receipt']['path'])
        assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    return plan


if __name__=='__main__':
    group2=parent.paired.group1.group2
    main=FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
