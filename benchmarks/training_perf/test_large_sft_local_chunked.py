"""CPU semantics checks; these do not qualify Flash BF16 arithmetic."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "local_chunked", Path(__file__).with_name("large_sft_local_chunked.py"))
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)


@pytest.mark.parametrize("length", [1, 4096, 4097, 32212, 32768])
def test_bottom_right_window_mapping(length):
    covered = []
    for start, end, key_start in local.chunks(length):
        lq, lk = end - start, end - key_start
        for qi in {0, lq - 1}:
            # Flash causal/window positions use the Lk-Lq bottom-right offset.
            position = qi + lk - lq
            admitted = range(max(0, position - 1023), position + 1)
            actual = [key_start + ki for ki in admitted]
            global_q = start + qi
            assert actual == list(range(max(0, global_q - 1023), global_q + 1))
            assert max(actual) <= global_q
        covered.extend(range(start, end))
    assert covered == list(range(length))


def test_flash_max_lengths_and_window(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    calls = []

    def fw(q, k, v, *args, **kwargs):
        calls.append((args, kwargs))
        return torch.zeros_like(q), None, None, None, None

    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(
        _flash_attention_forward=fw)))
    q = torch.zeros(1, 4, 3, 2)
    k = torch.zeros(1, 2, 7, 2)
    assert local._chunk(fake, q, k, k).shape == (1, 3, 4, 2)
    args, kwargs = calls[0]
    assert args[2:4] == (3, 7)
    assert args[5:7] == (True, False)
    assert kwargs == dict(scale=1.0, window_size_left=1023, window_size_right=0)


def test_gqa_overlap_forward_and_gradients(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(local, "WINDOW", 4)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(31)
    q = torch.randn(1, 4, 11, 3, generator=generator, dtype=torch.float64)
    k = torch.randn(1, 2, 11, 3, generator=generator, dtype=torch.float64)
    v = torch.randn(1, 2, 11, 3, generator=generator, dtype=torch.float64)
    go = torch.randn(1, 11, 4, 3, generator=generator, dtype=torch.float64)

    def reference(q, k, v, incoming=None):
        q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
        kr, vr = (t.repeat_interleave(2, dim=1) for t in (k, v))
        lq, lk = q.shape[2], k.shape[2]
        positions = torch.arange(lq)[:, None] + lk - lq
        keys = torch.arange(lk)[None, :]
        mask = (keys <= positions) & (keys > positions - 4)
        scores = q @ kr.transpose(-1, -2)
        out = (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ vr).transpose(1, 2)
        if incoming is None:
            return out.detach()
        return torch.autograd.grad(out, (q, k, v), incoming)

    monkeypatch.setattr(local, "_chunk", lambda _torch, *args: reference(*args))
    assert torch.allclose(local._forward(torch, q, k, v, 3), reference(q, k, v), atol=1e-12)
    actual = local._vjp(torch, q, k, v, go, 3)
    expected = reference(q, k, v, go)
    assert torch.allclose(actual[0], expected[0], atol=1e-12)
    # Accumulation is intentionally FP32 even for this FP64 mathematical oracle.
    for got, want in zip(actual[1:], expected[1:]):
        assert torch.allclose(got, want, atol=3e-7, rtol=1e-6)


def test_explicit_admission():
    with pytest.raises(ValueError, match="admission"):
        local.create(None)
