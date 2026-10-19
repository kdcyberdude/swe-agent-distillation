from copy import deepcopy
import pytest

from benchmarks.training_perf import large_sft_native_fusion_admission as admission


def complete_result():
    return dict(candidate_selected_screen_pass=True,native_selected_screen_pass=True,
        candidate_outlier_review_required=False,native_outlier_review_required=False,
        semantics={arm:{'passed':True} for arm in ('native','candidate')},
        full_forward_bit_comparison={'passed':True,'different_BF16_bit_patterns':0},
        full_gradient_bytes_equal_current=[True,True,True])


def test_selected_numerics_cannot_hide_full_gradient_or_forward_byte_failure():
    good = complete_result();admission.operation_gate('native-delta-full-gpu2',good)
    for field,value in [('full_gradient_bytes_equal_current',[True,False,True]),
                        ('full_forward_bit_comparison',{'passed':False,'different_BF16_bit_patterns':1})]:
        bad = deepcopy(good);bad[field] = value
        with pytest.raises(AssertionError):admission.operation_gate('native-delta-full-gpu2',bad)


def test_odd_tail_gate_requires_dense_and_actual_incoming_at_all_declared_lengths():
    result = dict(passed=True,cases=[dict(classes=n,incoming=kind,passed=True,
        delta_bytes_equal=True,max_absolute_difference=0) for n in (32101,32142,32157,32212)
        for kind in ('actual','seeded_dense')])
    admission.operation_gate('native-delta-odd-gpu5',result)
    result['cases'][-1]['delta_bytes_equal'] = False
    with pytest.raises(AssertionError):admission.operation_gate('native-delta-odd-gpu5',result)
