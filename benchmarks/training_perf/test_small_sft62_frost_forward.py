import sys
from pathlib import Path
from types import SimpleNamespace

import torch

import small_sft62_frost_forward as candidate
import small_sft62_global_capture_worker as worker


def test_mqa_views_and_natural_log_stats_preserved(monkeypatch):
    q = torch.randn(1, 73, 8, 512, dtype=torch.bfloat16)
    k, v = [torch.randn(1, 73, 1, 512, dtype=torch.bfloat16).expand_as(q) for _ in range(2)]
    y = torch.empty_like(q)
    lse = torch.randn(1, 8, 73)
    def call(qh, kh, vh, **kwargs):
        assert torch.equal(qh, q.transpose(1, 2))
        assert kh.shape == vh.shape == (1, 1, 73, 512)
        assert kh.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
        assert kwargs == dict(is_causal=True, scale_softmax=1., q_tile=64, kv_tile=32)
        return dict(o_tensor=y.transpose(1, 2), lse_tensor=lse)
    monkeypatch.setitem(sys.modules, 'cudnn.sdpa.fwd', SimpleNamespace(sdpa_fwd_wrapper_dsl_sm120=call))
    actual, stats = candidate.forward(torch, q, k, v)
    assert actual.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()
    assert stats is lse


def test_distinct_heads_not_collapsed(monkeypatch):
    q, k, v = [torch.randn(1, 17, 8, 512, dtype=torch.bfloat16) for _ in range(3)]
    def call(qh, kh, vh, **kwargs):
        assert torch.equal(kh, k.transpose(1, 2)) and torch.equal(vh, v.transpose(1, 2))
        return dict(o_tensor=qh, lse_tensor=torch.empty(1, 8, 17))
    monkeypatch.setitem(sys.modules, 'cudnn.sdpa.fwd', SimpleNamespace(sdpa_fwd_wrapper_dsl_sm120=call))
    assert torch.equal(candidate.forward(torch, q, k, v)[0], q)


def test_capture_uses_current_recipe_and_all_device_rms():
    text = worker.rewrite(Path(worker.__file__).with_name('small_sft_forward_cache_run.py').read_text())
    compile(text, 'current_capture', 'exec')
    assert 'import small_sft62_all_rms_binding as residual_rms' in text
    assert 'small_sft_compressed_mlp_scratch_binding' in text
    assert 'module.main = _capture_native(module.main)' in text
