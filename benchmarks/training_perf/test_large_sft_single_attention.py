"""CPU semantics and contraction dispatch; no CUDA numerical qualification."""
from types import ModuleType
import pytest
from benchmarks.training_perf import large_sft_single_attention as sibling
from benchmarks.training_perf import large_sft_batched_attention as base


def test_exact_two_seams_inverse_and_lengths():
    changed = sibling.source()
    for before, after in reversed(sibling.SEAMS):
        assert changed.count(after) == 1
        changed = changed.replace(after, before, 1)
    assert changed == sibling.BASE.read_text()
    assert sibling.LENGTHS == base.LENGTHS


class CPU:
    def __init__(self, torch):
        self.torch = torch
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def bmm(self, a, b, *, out_dtype):
        assert a.dtype == b.dtype == self.torch.bfloat16
        assert out_dtype == self.torch.float32
        self.calls += 1
        return self.torch.bmm(a.float(), b.float())


@pytest.mark.parametrize("window,groups", [(1024, 2), (None, 8)])
def test_forward_backward_single_contraction_semantics(window, groups):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(63)
    length, kv, dim = 7, 4, 8
    q = (torch.randn(1, kv * groups, length, dim, generator=generator) * .2).bfloat16()
    k = (torch.randn(1, kv, length, dim, generator=generator) * .2).bfloat16()
    v = torch.randn(1, kv, length, dim, generator=generator).bfloat16()
    go = torch.randn(1, length, kv * groups, dim, generator=generator).bfloat16()
    module = ModuleType("single_cpu_math")
    exec(compile(sibling.source(), str(sibling.BASE), "exec"), module.__dict__)
    cpu = CPU(torch)
    y = module._compute(cpu, q, k, v, window)
    forward_calls = cpu.calls
    gradients = module._compute(cpu, q, k, v, window, go)
    backward_calls = cpu.calls - forward_calls
    batches = 1 if window is not None else 2
    assert forward_calls == 2 * batches
    assert backward_calls == (3 + 2 * groups) * batches
    qr, kr, vr = (x.float().requires_grad_() for x in (q, k, v))
    logits = qr @ kr.repeat_interleave(groups, 1).transpose(-1, -2)
    mask = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
    reference = (logits.masked_fill(~mask, -torch.inf).softmax(-1) @ vr.repeat_interleave(groups, 1)).transpose(1, 2)
    reference_grad = torch.autograd.grad(reference, (qr, kr, vr), go.float())
    for observed, ideal, tolerance in zip((y, *gradients), (reference, *reference_grad), (.01, .02, .02, .02)):
        assert (observed.float() - ideal).norm() / ideal.norm() < tolerance
    assert not bool(gradients[0][:, :, 0].count_nonzero())
    zero = module._compute(cpu, q, k, v, window, torch.zeros_like(go))
    assert all(not bool(x.count_nonzero()) for x in zero)


def test_explicit_admission():
    with pytest.raises(ValueError, match="admission"):
        sibling.create(None)


def test_nonzero_singleton_semantics():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(64)
    q = torch.randn(1, 8, 1, 8, generator=generator).bfloat16()
    k = torch.randn(1, 4, 1, 8, generator=generator).bfloat16()
    v = torch.randn(1, 4, 1, 8, generator=generator).bfloat16()
    go = torch.randn(1, 1, 8, 8, generator=generator).bfloat16()
    assert bool(go.count_nonzero())
    module = ModuleType("single_cpu_singleton")
    exec(compile(sibling.source(), str(sibling.BASE), "exec"), module.__dict__)
    cpu = CPU(torch)
    y = module._compute(cpu, q, k, v, 1024)
    dq, dk, dv = module._compute(cpu, q, k, v, 1024, go)
    assert torch.equal(y, v.repeat_interleave(2, 1).transpose(1, 2))
    assert not bool(dq.count_nonzero()) and not bool(dk.count_nonzero())
    assert torch.equal(dv, go.float().reshape(1, 1, 4, 2, 8).sum(3).transpose(1, 2).bfloat16())
