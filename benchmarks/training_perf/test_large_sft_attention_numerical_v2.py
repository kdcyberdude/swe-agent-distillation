"""CPU checks for fresh numerical-policy helpers; no backend qualification."""
import pytest
import torch
from benchmarks.training_perf.large_sft_attention_numerical_v2 import (
    compare, contraction_bounds, semantic_incoming, singleton_inputs,
    singleton_reference_and_bounds,
)


def test_singleton_chooses_nonzero_row_when_last_is_zero():
    q = torch.ones(1, 4, 5, 3, dtype=torch.bfloat16)
    k = torch.ones(1, 2, 5, 3, dtype=torch.bfloat16)
    incoming = torch.zeros(1, 5, 4, 3, dtype=torch.bfloat16)
    incoming[:, 2] = 1
    qs, ks, vs, go = singleton_inputs(q, k, k, incoming)
    assert go.count_nonzero() == 12
    y, dv, dq_bound, dk_bound = singleton_reference_and_bounds(qs, ks, vs, go)
    assert y.shape == go.shape
    assert torch.equal(dv, torch.full_like(ks, 2))
    assert bool((dq_bound > 0).all() and (dk_bound > 0).all())
    with pytest.raises(ValueError, match="nonzero"):
        singleton_inputs(q, k, k, torch.zeros_like(incoming))


@pytest.mark.parametrize("length", [1, 13, 129])
@pytest.mark.parametrize("sparse", [False, True])
def test_independent_semantic_gradients_cover_partial_tails(length, sparse):
    incoming = semantic_incoming(length, 4, 8, sparse=sparse)
    assert incoming.dtype == torch.bfloat16 and incoming.count_nonzero()
    if sparse and length > 3:
        assert not incoming[:, :-3].count_nonzero()


def test_single_key_reference_has_exact_zero_query_and_key_derivatives():
    q = torch.tensor([[.5, -1.]])
    k = torch.tensor([[2., .25]])
    v = torch.tensor([[1., -2.]])
    go = torch.tensor([[.25, .5]])
    reference, bounds = contraction_bounds(q, k, v, go, torch.ones(1, 1, dtype=torch.bool))
    assert torch.equal(reference['Y'], v.double())
    assert not reference['gQ'].count_nonzero() and not reference['gK'].count_nonzero()
    assert torch.equal(reference['gV'], go.double())
    assert all(torch.isfinite(x).all() for x in bounds.values())


def test_bound_does_not_approve_a_large_cancellation_error():
    reference = torch.tensor([1., -1., 0.])
    actual = torch.tensor([1., -1., .001])
    metrics = compare(actual, reference, torch.full_like(reference, .0001), 'gQ')
    assert metrics['relative_L2'] < .02
    assert metrics['coordinate_bound_violations'] == 1
    assert not metrics['conditional_pass'] and not metrics['qualification_pass']


def test_ideal_bf16_cast_is_within_propagated_contraction_envelope():
    q = torch.tensor([[.5, -.25], [.25, .75]], dtype=torch.bfloat16)
    k = q.flip(0)
    v = torch.tensor([[1., -2.], [.5, 3.]], dtype=torch.bfloat16)
    go = torch.tensor([[.25, .5], [-.5, .125]], dtype=torch.bfloat16)
    reference, bounds = contraction_bounds(q, k, v, go, torch.ones(2, 2, dtype=torch.bool).tril())
    for name, value in reference.items():
        assert (value.bfloat16().double()-value).abs().le(bounds[name]).all()


def test_v3_exempts_only_unavoidable_bf16_representation_error():
    from benchmarks.training_perf.large_sft_attention_numerical_v2 import operation_errors
    # A large isolated coordinate makes final BF16 rounding exceed .25 RMS.
    reference = torch.zeros(1, 65536, 1)
    reference[0, 0, 0] = 1.003
    metrics = operation_errors(torch, reference.bfloat16(), reference, 'gQ')
    assert not metrics['original_policy_passed']
    assert metrics['passed']
    assert metrics['max_representation_excess_over_RMS'] == 0
    actual = reference.bfloat16()
    actual[0, 1, 0] = .002
    metrics = operation_errors(torch, actual, reference, 'gQ')
    assert metrics['relative_L2'] < .02
    assert metrics['max_representation_excess_over_RMS'] > .25
    assert not metrics['passed']


def test_v3_zero_reference_and_nonfinite_output_fail():
    from benchmarks.training_perf.large_sft_attention_numerical_v2 import operation_errors
    reference = torch.zeros(1, 2, 3)
    assert operation_errors(torch, reference, reference, 'Y')['passed']
    assert not operation_errors(torch, torch.ones_like(reference), reference, 'Y')['passed']
    assert not operation_errors(torch, torch.full_like(reference, float('nan')), reference, 'Y')['passed']


def test_v3_oracle_retains_original_sanity_policy():
    from benchmarks.training_perf.large_sft_attention_numerical_v2 import operation_errors
    reference = torch.ones(1, 2, 3, dtype=torch.float64)
    metrics = operation_errors(torch, reference+.0002, reference, 'Y', oracle=True)
    assert not metrics['passed'] and not metrics['original_policy_passed']
    assert 'max_representation_excess_over_RMS' not in metrics
