"""Captured NVTX graph IDs fold without aliasing sizes or kernel identity."""
import pytest

from benchmarks.training_perf import small_sft_operator_shapes_costs as costs


@pytest.mark.parametrize('sequence',['',', seq = 1'])
def test_actual_call_ids_fold_with_sizes_preserved(sequence):
    name = 'aten::mm'+sequence+', op_id = 33344, sizes = [[32142, 1536], [1536, 8960]], input_op_ids = [(33338,0), (33332,0)]/gemm'
    assert costs.operator_name(name)==('aten::mm, sizes = [[32142, 1536], [1536, 8960]]','gemm')


def test_distinct_shapes_remain_distinct():
    template = 'aten::bmm, op_id = 7, sizes = [[4, {}, 512], [4, 512, 32101]], input_op_ids = []/gemm'
    assert costs.operator_name(template.format(2048))!=costs.operator_name(template.format(4096))


def test_unannotated_kernel_and_nested_label_remain_opaque():
    assert costs.operator_name('forward')==('(unannotated)','forward')
    assert costs.operator_name('cub::DeviceReduce::Sum/kernel')==('cub::DeviceReduce::Sum','kernel')
