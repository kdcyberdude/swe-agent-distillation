import torch

from benchmarks.training_perf import large_sft_centered_dual_forward as candidate


def test_centering_source_inverse_preserves_every_other_kernel_expression():
    source = candidate.source()
    for before,after in reversed(candidate.SEAMS):source = source.replace(after,before,1)
    assert source == candidate.parent.KERNEL_SOURCE


def test_center_before_exp2_units_avoids_large_logit_cancellation():
    scores = torch.tensor([100000.,100000.0078125,100000.03125,99999.984375],dtype=torch.float32)
    factor = 1.4426950408889634
    old = torch.exp2(scores*factor-(scores*factor).max())
    new = torch.exp2((scores-scores.max())*factor)
    reference = torch.exp(scores.double()-scores.double().max())
    assert (new.double()-reference).abs().max() < 1e-7
    assert (old.double()-reference).abs().max() > 1e-3
