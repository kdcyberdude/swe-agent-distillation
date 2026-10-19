"""Check the sparse-support FP64 oracle and reversible native-op controls."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import small_sft_flash_repeat as candidate


@pytest.mark.parametrize('window', [3, 512])
def test_fp64_reference_matches_dense_autograd_on_represented_bf16(window):
    torch.manual_seed(258)
    represented = [torch.randn(1, 7, 2, 4, dtype=torch.bfloat16)*.2 for _ in range(3)]
    incoming = torch.zeros_like(represented[0])
    incoming[:, [3, 5]] = torch.randn(1, 2, 2, 4, dtype=torch.bfloat16)*.1
    q, k, v = [x.double().requires_grad_() for x in represented]
    score = q.transpose(1, 2)@k.transpose(1, 2).transpose(-1, -2)
    rows, cols = torch.arange(7)[:, None], torch.arange(7)[None, :]
    mask = (cols <= rows) & (cols > rows-window)
    probability = score.masked_fill(~mask, -torch.inf).softmax(-1)
    output = (probability@v.transpose(1, 2)).transpose(1, 2)
    (output*incoming.double()).sum().backward()
    ref = candidate.reference(torch, *represented, incoming, window=window)
    start, stop = ref['key_range']
    torch.testing.assert_close(ref['Y'], output.detach().index_select(1, ref['indices']), rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(ref['dQ'], q.grad.index_select(1, ref['indices']), rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(ref['dK'], k.grad[:, start:stop], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(ref['dV'], v.grad[:, start:stop], rtol=1e-12, atol=1e-14)
    assert q.grad.count_nonzero() == ref['dQ'].count_nonzero()
    assert k.grad.count_nonzero() == ref['dK'].count_nonzero()
    assert v.grad.count_nonzero() == ref['dV'].count_nonzero()


def test_deterministic_flag_and_warn_only_restore_after_failure():
    old, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False, warn_only=True)
        with pytest.raises(RuntimeError, match='partial'):
            with candidate.deterministic(torch, True):
                assert torch.are_deterministic_algorithms_enabled()
                assert not torch.is_deterministic_algorithms_warn_only_enabled()
                raise RuntimeError('partial')
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(old, warn_only=warn)
    assert not torch.cuda.is_initialized()


def test_native_packet_owner_restores_without_changing_other_rank(tmp_path):
    original = torch.ops.aten._flash_attention_backward
    with candidate.binding(torch, rank=1, output=tmp_path):
        assert torch.ops.aten._flash_attention_backward is original
        assert torch.equal(torch.ones(3)+torch.ones(3), torch.full((3,), 2.))
    assert torch.ops.aten._flash_attention_backward is original


def test_real_dispatch_forwards_once_without_packet_mutation_and_retires():
    calls = []
    operation = torch.ops.aten.add.Tensor
    packet = torch.ops.aten.add

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return operation(*args, **kwargs)

    probe = SimpleNamespace(call=record)
    values = torch.ones(3)
    with pytest.raises(RuntimeError, match='partial'):
        with candidate.Observer(operation, probe):
            assert torch.equal(values+values, torch.full((3,), 2.))
            assert torch.ops.aten.add is packet
            raise RuntimeError('partial')
    assert torch.equal(values+values, torch.full((3,), 2.))
    assert len(calls) == 1 and torch.ops.aten.add is packet
