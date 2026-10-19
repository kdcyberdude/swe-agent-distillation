import pytest

from benchmarks.training_perf import large_sft_marlin_mn_swizzle as candidate


def test_original_and_swizzled_schedules_cover_every_output_with_same_full_K():
    parallel,columns,inner,blocks = 16,168,84,128
    total = parallel*columns
    tail = total%blocks
    if tail*3<=blocks:tail+=blocks
    first_count = (total-tail)//blocks
    iterations = (inner*tail+blocks-1)//blocks
    assert tail == blocks and iterations == inner and first_count == 20
    native,reordered = {},{}
    for block in range(blocks):
        indices = [block+wave*blocks for wave in range(first_count)]
        indices.append(total-tail+block)
        for index in indices:
            old,new = (index//columns,index%columns),(index%parallel,index//parallel)
            assert old not in native and new not in reordered
            native[old] = reordered[new] = tuple(range(inner))
    assert native == reordered and len(native) == 2688
    assert [((index%parallel),(index//parallel)) for index in range(16)] == [(row,0) for row in range(16)]


def test_only_two_schedule_seams_change_and_source_drift_is_rejected():
    source = '\n'.join(before for before,_ in candidate.SEAMS)
    changed = candidate.transform(source)
    for before,after in reversed(candidate.SEAMS):changed = changed.replace(after,before)
    assert changed == source
    with pytest.raises(AssertionError):candidate.transform(source+candidate.SEAMS[0][0])


def test_generated_namespace_definition_matches_selected_kernel():
    for label in ('original','swizzled'):
        namespace = 'sft_marlin_'+label+'_v1'
        source = candidate.CUDA.replace('KERNEL_NAMESPACE',namespace)
        assert '#define MARLIN_NAMESPACE_NAME '+namespace+'\n' in source
        assert 'return '+namespace+'::Marlin<' in source
        assert 'KERNEL_NAMESPACE' not in source and 'MARLIN_sft_' not in source
