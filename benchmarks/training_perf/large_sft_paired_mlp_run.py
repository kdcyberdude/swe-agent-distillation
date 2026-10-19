"""Bounded 4090 paired-row MLP pilot on the exact score/delta control."""
from contextlib import contextmanager
from types import FunctionType
import os

try:
    from . import large_sft_score_delta_run as parent
    from . import large_sft_paired_mlp as mlp
except ImportError:
    import large_sft_score_delta_run as parent
    import large_sft_paired_mlp as mlp

base = parent.base


@contextmanager
def scoped_binding(plan):
    original = mlp.group1.mlp_binding
    @contextmanager
    def binding(policy,torch,weights,*,enabled=False):
        with original(policy,torch,weights,enabled=enabled) as stats:
            if weights.backend.owner.device.index in (2,3,4):
                stats['retained_original_1024_tile_graphs'] = False
                stats['MLP_graph_rows'] = 2048
                stats['physical_forward_GEMM_rows'] = 1024
                stats['MLP_VJP_full_rows'] = 2048
            with mlp.binding(policy,torch,weights,plan):yield stats
    mlp.group1.mlp_binding = binding
    try:yield
    finally:
        assert mlp.group1.mlp_binding is binding
        mlp.group1.mlp_binding = original


def rank_main(plan,output):
    try:
        with scoped_binding(plan):result = parent.rank_main(plan,output)
        assert len(mlp.REPORTS) == 3 and all(r['closed'] and not r['failed'] for r in mlp.REPORTS)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.paired-MLP.json',mlp.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['pair4090_MLP_backward_rows'] == 2048
    assert plan['MLP_physical_forward_rows'] == 1024
    assert plan['all_actual_warm_MLP_forward_and_VJP_bit_checks'] is True
    record = plan['paired_MLP_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] and admission['all8_full_Y_gX_bytes_equal_original1024']
    assert admission['all48_fixed_FP64_primitive_checks_passed']
    source = os.path.abspath(mlp.__file__)
    assert admission['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
    for row in admission['records']:
        for field in ('result','receipt'):
            assert base.sha(row[field]['path']) == row[field]['sha256']
        receipt = base.read(row['receipt']['path'])
        assert receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed'
    return plan


if __name__ == '__main__':
    group2 = mlp.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
