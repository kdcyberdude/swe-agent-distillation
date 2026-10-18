"""Inner operator annotations retain their outer MLP launch ownership."""
import pytest

from benchmarks.training_perf import small_sft_operator_shapes_summary as summary


def projection():
    return dict(Name='MLP_forward/tokens=12288/chunk=0',PID='10',TID='20',
        **{'Orig Start (ns)':'100','Orig Duration (ns)':'100','Projected Start (ns)':'300','Projected Duration (ns)':'30'})


def launch(at=120,duration=10,name='aten::mm, seq = 98, sizes = [[2,3],[3,4]]/gemm'):
    return dict(PID='10',TID='20',DevId='0',**{'API Start (ns)':str(at),'API Dur (ns)':str(duration),
        'Kernel Start (ns)':'300','Kernel Dur (ns)':'30','Kernel Name':name})


def test_inner_operator_label_joins_enclosing_mlp_by_launch():
    row = launch();frames,joined = summary.join_launches([projection()],[row])
    assert len(frames)==1 and frames[0]['phase']=='forward' and frames[0]['tokens']==12288
    assert frames[0]['kernels']==[(300,330)]
    assert joined[(0,300,30,row['Kernel Name'])] is frames[0]
    assert summary.operator_name(row['Kernel Name'])==('aten::mm, sizes = [[2,3],[3,4]]','gemm')


def test_kernel_after_cpu_scope_is_not_attributed_by_gpu_overlap():
    inside = launch();outside = launch(at=201,name='aten::add/kernel')
    frames,joined = summary.join_launches([projection()],[inside,outside])
    assert joined[(0,300,30,outside['Kernel Name'])] is None
    assert frames[0]['kernels']==[(300,330)]


@pytest.mark.parametrize('rows',[[launch(),launch()],[launch(at=195,duration=10)]])
def test_ambiguous_or_cross_boundary_launch_stops(rows):
    with pytest.raises(AssertionError):summary.join_launches([projection()],rows)


def test_unannotated_kernel_is_not_given_an_operator():
    assert summary.operator_name('forward')==('(unannotated)','forward')
    assert summary.operator_name('MmBackward0, stashed seq = 43/kernel')==('MmBackward0','kernel')


def test_legacy_subset_and_recovered_nested_kernel_are_disjoint():
    outer = launch(name='MLP_forward/tokens=12288/chunk=0/gemm')
    inner = launch(name='cub::DeviceReduce::Sum/reduce')
    inner['Kernel Start (ns)'] = '340'
    inner['Kernel Dur (ns)'] = '5'
    frames,joined = summary.join_launches([projection()],[outer,inner])
    assert frames[0]['kernels']==[(300,330),(340,345)]
    assert frames[0]['legacy_kernels']==[(300,330)]
    assert frames[0]['nested_kernels']==[(340,345)]
    assert all(frame is frames[0] for frame in joined.values())


def test_legacy_label_outside_cpu_enclosure_stops():
    row = launch(at=201,name='MLP_forward/tokens=12288/chunk=0/gemm')
    with pytest.raises(AssertionError):summary.join_launches([projection()],[row])
