"""State rounding is isolated from the useful BF16/F32 contractions."""
import pytest
import torch

from benchmarks.training_perf import small_sft_forward_state as candidate


def test_exact_source_inverse_and_fp32_dot_operands():
    original, changed = candidate.native().SOURCE, candidate.source()
    assert original.count('tl.dot(') == changed.count('tl.dot(') == 2
    assert 'score=tl.dot(q,k,score)' in changed
    assert 'value,numerator.to(tl.float32)*alpha[:,None])' in changed
    assert 'out_dtype=tl.float16' not in changed
    for before, after in reversed(candidate.EDITS):
        changed = changed.replace(after, before, 1)
    assert changed == original
    assert candidate.forward.__globals__['CONFIGS'] is candidate.CONFIGS


@pytest.mark.parametrize('uniform', (False, True))
def test_online_state_sanity_against_independent_fp64(uniform):
    # Six ragged causal rows spanning 33 key blocks; this is a CPU sanity check,
    # not the required captured full32K Y/dQ/dK/dV qualification.
    torch.manual_seed(72)
    positions = torch.tensor([0, 3, 31, 127, 255, 512])
    q = (torch.randn(6, 512)*(.0 if uniform else .1)).bfloat16()
    k = (torch.randn(513, 512)*.1).bfloat16()
    v = torch.randn(513, 512).bfloat16()
    scores = q.double()@k.double().T
    mask = torch.arange(513)[None, :] <= positions[:, None]
    expected = scores.masked_fill(~mask, -torch.inf).softmax(-1)@v.double()
    maximum = torch.full((6,), -torch.inf)
    denominator = torch.zeros(6)
    numerator = torch.zeros((6, 512), dtype=torch.float16)
    for start in range(0, 513, 16):
        stop = min(start+16, 513)
        score = (q.float()@k[start:stop].float().T).masked_fill(~mask[:, start:stop], -torch.inf)
        updated = torch.maximum(maximum, score.max(1).values)
        alpha = (maximum-updated).exp()
        p = (score-updated[:, None]).exp()
        numerator = (numerator.float()*alpha[:, None]+p.bfloat16().float()@v[start:stop].float()).half()
        denominator = denominator*alpha+p.sum(1)
        maximum = updated
    actual = (numerator.float()/denominator[:, None]).bfloat16().double()
    assert bool(torch.isfinite(actual).all())
    error = actual-expected
    assert float(error.norm()/expected.norm()) <= .01
    assert float(error.abs().max()/expected.abs().max()) <= .10
