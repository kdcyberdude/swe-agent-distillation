"""Model pilot for byte-screened SM89 MLP provider selection at original M1024."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
import os

try:
    from . import large_sft_async_cache_run as parent
    from . import large_sft_mlp_lt as mlp
except ImportError:
    import large_sft_async_cache_run as parent
    import large_sft_mlp_lt as mlp

base = parent.base


def make_run(*args):
    original = parent.cache.binding
    @contextmanager
    def binding(policy,weights,plan):
        with original(policy,weights,plan) as stats:
            with mlp.scope(policy,weights,plan):yield stats
    cache = SimpleNamespace(**{**vars(parent.cache),'binding':binding})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'cache':cache},
        'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert len(mlp.REPORTS) == 3 and all(r['closed'] and not r['failed'] for r in mlp.REPORTS)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.mlp-lt.json',mlp.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['SM89_MLP_gate_up_Lt_1024'] is True and plan['all_eligible_warm_VJP_BF16_bit_check'] is True
    record = plan['mlp_lt_closed_operation']
    assert base.sha(record['path']) == record['sha256'] and base.sha(record['receipt_path']) == record['receipt_sha256']
    screen = base.read(record['path'])
    receipt = base.read(record['receipt_path'])
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
    assert screen['physical_gpu'] == 2 and screen['complete'] and screen['passed'] and len(screen['cases']) == 24
    chosen = [c for c in screen['cases'] if c['rows'] == 1024 and c['stem'].split('.')[-1] in ('gate_proj','up_proj')]
    assert len(chosen) == 4 and all(c['all_BF16_bytes_equal_native'] and c['passed'] and c['cublaslt_speedup'] > 1.15 for c in chosen)
    source = os.path.abspath(mlp.operation.__file__)
    assert screen['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
    reference = plan['mlp_lt_control']
    assert base.sha(reference['path']) == reference['sha256']
    control = base.read(reference['path'])
    assert control['all_state_tensor_bytes_equal_control'] and control['total_state_tensors'] == 5280
    return plan


if __name__ == '__main__':
    group2 = parent.parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
