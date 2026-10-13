"""CPU checks for native attention mask, layout, and shared-KV dispatch."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from benchmarks.training_perf.large_sft_attention import (
    _efficient, _flash, backend_for, create,
)


def test_only_the_two_model_attention_geometries_are_selected():
    assert backend_for(256, 1024) == "flash_window"
    assert backend_for(512, None) == "efficient_causal"
    for dimension, window in ((256, None), (512, 1024), (128, 1024), (256, 1023)):
        with pytest.raises(ValueError):
            backend_for(dimension, window)
    with pytest.raises(ValueError):
        create(None)


@pytest.mark.parametrize("length", [13, 1924, 32101, 32768])
def test_flash_dense_schema_and_output_layout_without_cuda(length):
    q = torch.empty((1, 32, length, 256), dtype=torch.bfloat16, device="meta")
    k = torch.empty((1, 16, length, 256), dtype=torch.bfloat16, device="meta")
    incoming = torch.empty((1, length, 32, 256), dtype=torch.bfloat16, device="meta")
    assert _flash(torch, q, k, k).shape == incoming.shape
    gradients = _flash(torch, q, k, k, incoming)
    assert [x.shape for x in gradients] == [q.shape, k.shape, k.shape]


def test_flash_forward_and_backward_use_the_same_strict_window():
    q = torch.zeros(1, 32, 2, 256, dtype=torch.bfloat16)
    k = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16)
    go = q.transpose(1, 2)
    forward = Mock(return_value=(go, None, None, None, None))
    backward = Mock(return_value=(go, k.transpose(1, 2), k.transpose(1, 2)))
    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(
        _flash_attention_forward=forward, _flash_attention_backward=backward)))
    _flash(fake, q, k, k, go)
    for operation in (forward, backward):
        kwargs = operation.call_args.kwargs
        assert kwargs["scale"] == 1.0
        assert kwargs["window_size_right"] == 0
        # Compare the backend's inclusive distance convention to the model's
        # strict inequality at the initial, boundary, and final query rows.
        for query in (0, 1023, 1024, 32767):
            for key in (0, query-1024, query-1023, query, query+1):
                actual = 0 <= key <= query and key >= query-kwargs["window_size_left"]
                expected = 0 <= key <= query and key > query-1024
                assert actual == expected
    assert forward.call_args.args[7:10] == (0.0, True, False)
    assert backward.call_args.args[10:12] == (0.0, True)


def test_global_one_group_repeats_kv_and_sums_gradients_in_fp32():
    q = torch.zeros(1, 8, 3, 512, dtype=torch.bfloat16)
    k = torch.arange(3*512, dtype=torch.float32).reshape(1, 1, 3, 512).to(torch.bfloat16)
    v = -k
    go = torch.ones(1, 3, 8, 512, dtype=torch.bfloat16)
    # Cancellation exposes a reduction performed by repeated BF16 additions.
    per_head = torch.tensor([256, .5, -256, .25, 0, 0, 0, 0], dtype=torch.bfloat16)
    dk = per_head[None, None, :, None].expand_as(go).contiguous()
    dv = -dk
    forward = Mock(return_value=(torch.zeros_like(go), None, None, None, 3, 3))
    backward = Mock(return_value=(go, dk, dv, None))
    fake = SimpleNamespace(ops=SimpleNamespace(aten=SimpleNamespace(
        _efficient_attention_forward=forward, _efficient_attention_backward=backward)))
    dq, actual_k, actual_v = _efficient(fake, q, k, v, go)
    for original, repeated in zip((k, v), forward.call_args.args[1:3]):
        assert repeated.shape == (1, 3, 8, 512)
        for head in range(8):
            assert torch.equal(repeated[:, :, head], original[:, 0])
    assert forward.call_args.args[3:8] == (None, None, None, None, None)
    assert forward.call_args.args[8:] == (0.0, 1, True)
    assert backward.call_args.args[11] == 0.0
    assert backward.call_args.args[14:16] == (1, False)
    assert backward.call_args.kwargs["num_splits_key"] == 1
    assert all(call.call_args.kwargs["scale"] == 1.0 for call in (forward, backward))
    assert dq.shape == q.shape and actual_k.shape == actual_v.shape == k.shape
    assert torch.equal(actual_k, torch.full_like(k, .75))
    assert torch.equal(actual_v, torch.full_like(v, -.75))


def test_core_rejects_cpu_and_mismatched_grouping_before_kernel_dispatch():
    core = create(torch, enabled=True)
    q = torch.empty(1, 32, 7, 256, dtype=torch.bfloat16)
    k = torch.empty(1, 16, 7, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA BF16"):
        core.forward(q, k, k, 1024)
    with pytest.raises(ValueError, match="KV grouping"):
        core.forward(q, k[:, :8], k[:, :8], 1024)
