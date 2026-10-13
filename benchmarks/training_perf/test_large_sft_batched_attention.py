"""CPU batching/order/semantic checks; not CUDA numerical qualification."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("batched", Path(__file__).with_name("large_sft_batched_attention.py"))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CPU:
    def __init__(self, torch):
        self.torch = torch

    def __getattr__(self, name):
        return getattr(self.torch, name)

    def bmm(self, a, b, *, out_dtype):
        assert a.dtype == b.dtype == self.torch.bfloat16
        assert out_dtype == self.torch.float32
        return self.torch.bmm(a.float(), b.float())


@pytest.mark.parametrize("window,kv,groups", [(4, 4, 2), (None, 4, 8)])
def test_batched_equals_serial_groups_and_ideal_attention(monkeypatch, window, kv, groups):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(51)
    length, dim = 11, 8
    q = (torch.randn(1, kv * groups, length, dim, generator=generator) * 0.2).bfloat16()
    k = (torch.randn(1, kv, length, dim, generator=generator) * 0.2).bfloat16()
    v = torch.randn(1, kv, length, dim, generator=generator).bfloat16()
    incoming = torch.randn(1, length, kv * groups, dim, generator=generator).bfloat16()
    # Three descending tiles and a partial tail exercise local overlap carry.
    def small_blocks(length, window, reverse=False):
        rows = [(s, min(s + 4, length), 0 if window is None else max(0, s - window + 1))
                for s in range(0, length, 4)]
        return list(reversed(rows)) if reverse else rows
    monkeypatch.setattr(module, "blocks", small_blocks)
    cpu = CPU(torch)
    output = module._compute(cpu, q, k, v, window)
    gradients = module._compute(cpu, q, k, v, window, incoming)
    serial_y, serial_q, serial_k, serial_v = [], [], [], []
    for head in range(kv):
        first, last = head * groups, (head + 1) * groups
        qs, ks, vs, go = q[:, first:last], k[:, head:head + 1], v[:, head:head + 1], incoming[:, :, first:last]
        serial_y.append(module._compute(cpu, qs, ks, vs, window))
        dq, dk, dv = module._compute(cpu, qs, ks, vs, window, go)
        serial_q.append(dq)
        serial_k.append(dk)
        serial_v.append(dv)
    assert torch.equal(output, torch.cat(serial_y, 2))
    for actual, parts in zip(gradients, (serial_q, serial_k, serial_v)):
        assert torch.equal(actual, torch.cat(parts, 1))
    qr, kr, vr = (t.float().requires_grad_() for t in (q, k, v))
    logits = qr @ kr.repeat_interleave(groups, 1).transpose(-1, -2)
    positions = torch.arange(length)
    mask = positions[None, :] <= positions[:, None]
    if window is not None:
        mask &= positions[None, :] > positions[:, None] - window
    expected = (logits.masked_fill(~mask, -torch.inf).softmax(-1) @ vr.repeat_interleave(groups, 1)).transpose(1, 2)
    expected_grad = torch.autograd.grad(expected, (qr, kr, vr), incoming.float())
    for actual, ideal, tolerance in zip((output, *gradients), (expected, *expected_grad), (.01, .02, .02, .02)):
        relative = (actual.float() - ideal).norm() / ideal.norm()
        assert relative < tolerance
    assert not bool(gradients[0][:, :, 0].count_nonzero())


def test_singleton_nonzero_incoming():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(1)
    q = torch.randn(1, 8, 1, 8, generator=generator).bfloat16()
    k = torch.randn(1, 4, 1, 8, generator=generator).bfloat16()
    v = torch.randn(1, 4, 1, 8, generator=generator).bfloat16()
    incoming = torch.randn(1, 1, 8, 8, generator=generator).bfloat16()
    assert bool(incoming.count_nonzero())
    cpu = CPU(torch)
    y = module._compute(cpu, q, k, v, 1024)
    dq, dk, dv = module._compute(cpu, q, k, v, 1024, incoming)
    assert torch.equal(y, v.repeat_interleave(2, 1).transpose(1, 2))
    assert not bool(dq.count_nonzero())
    assert not bool(dk.count_nonzero())
    expected_dv = incoming.float().reshape(1, 1, 4, 2, 8).sum(3).transpose(1, 2).bfloat16()
    assert torch.equal(dv, expected_dv)


@pytest.mark.parametrize("window,tile", [(None, 256), (1024, 1024)])
def test_production_blocks(window, tile):
    rows = module.blocks(32212, window)
    assert rows[0] == (0, tile, 0)
    assert rows[-1][1] == 32212
    assert module.blocks(32212, window, True) == list(reversed(rows))
    for start, end, key_start in rows:
        assert end - start <= tile
        assert key_start == (0 if window is None else max(0, start - 1023))


def test_explicit_admission():
    with pytest.raises(ValueError, match="admission"):
        module.create(None)


@pytest.mark.parametrize("initial", [True, False])
def test_empty_fill_restores_on_success_and_exception(initial):
    from types import SimpleNamespace
    setting = SimpleNamespace(fill_uninitialized_memory=initial)
    fake = SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    flags = lambda: [True, False, False, False, False]
    with module._empty_fill(fake, flags):
        assert setting.fill_uninitialized_memory is False
    assert setting.fill_uninitialized_memory is initial
    with pytest.raises(RuntimeError, match="intentional"):
        with module._empty_fill(fake, flags):
            assert setting.fill_uninitialized_memory is False
            raise RuntimeError("intentional failure")
    assert setting.fill_uninitialized_memory is initial


def test_empty_fill_requires_strict_region():
    from types import SimpleNamespace
    setting = SimpleNamespace(fill_uninitialized_memory=True)
    fake = SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    with pytest.raises(ValueError, match="strict"):
        with module._empty_fill(fake, lambda: [False] * 5):
            pytest.fail("Must reject before entry")
    assert setting.fill_uninitialized_memory is True
