from copy import deepcopy

import pytest

from benchmarks.training_perf import large_sft_native_reduction_quality_pair as pair
from benchmarks.training_perf.test_large_sft_optimized_quality_pair import arm


def test_added_candidate_files_allow_unchanged_control_reuse():
    control = arm()
    control['plan'].update(attention='native_pack',source_sha256={'native.py':'original'})
    candidate = deepcopy(control)
    candidate['plan'].update(norm_native_reductions=True,source_sha256={'native.py':'original','new_norm.py':'new'})
    result = pair.compare(control,candidate)
    assert result['bounded_five_update_quality_passed'] and result['control_reused_without_GPU_rerun']
    assert result['candidate_only_source_sha256'] == {'new_norm.py':'new'}


@pytest.mark.parametrize('pins',[{'native.py':'changed','new_norm.py':'new'},{'new_norm.py':'new'}])
def test_changed_or_missing_control_dependency_is_rejected(pins):
    control = arm()
    control['plan'].update(attention='native_pack',source_sha256={'native.py':'original'})
    candidate = deepcopy(control)
    candidate['plan'].update(norm_native_reductions=True,source_sha256=pins)
    with pytest.raises(ValueError,match='control dependency'):
        pair.compare(control,candidate)
