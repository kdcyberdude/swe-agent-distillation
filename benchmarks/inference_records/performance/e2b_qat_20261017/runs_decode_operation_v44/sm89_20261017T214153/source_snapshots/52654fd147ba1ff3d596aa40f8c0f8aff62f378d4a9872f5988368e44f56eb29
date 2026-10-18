import inspect
from types import SimpleNamespace
from uuid import UUID

import pytest
import torch

import inference_adk_qat_attention_probe as probe


def tensors():
    q = torch.arange(32 * 2 * 2, dtype=torch.float32).reshape(32, 2, 2).to(torch.bfloat16)
    k, v = q[:, :1].contiguous(), (q[:, :1] + 1).contiguous()
    return q, k, v, dict(scale=1., sliding_window=[511, 0], logits_soft_cap=0.)


def test_native_paged_replay_keeps_original_KV_order_and_fresh_causal_metadata(monkeypatch):
    from vllm.v1.attention.ops import triton_unified_attention as native
    signature = inspect.signature(native.unified_attention)
    observed = {}
    def call(**kwargs):
        signature.bind(**kwargs)
        observed.update(kwargs)
        kwargs['out'].copy_(kwargs['q'])
    monkeypatch.setattr(native, 'unified_attention', call)
    q, k, v, metadata = tensors()
    actual = probe.native_runner(q, k, v, metadata)()
    assert torch.equal(actual, q)
    assert torch.equal(observed['k'].reshape_as(k), k)
    assert torch.equal(observed['v'].reshape_as(v), v)
    assert observed['block_table'].tolist() == [[0, 1]]
    assert observed['cu_seqlens_q'].tolist() == [0, 32]
    assert observed['seqused_k'].tolist() == [32]
    assert observed['causal'] is True and observed['softmax_scale'] == 1.
    assert observed['window_size'] == (511, 0)
    assert not torch.cuda.is_initialized()


def test_FlashInfer_uses_original_scale_and_no_second_RoPE_or_FP16_reduction(monkeypatch):
    import flashinfer
    signature = inspect.signature(flashinfer.single_prefill_with_kv_cache)
    observed = {}
    def call(q, k, v, **kwargs):
        signature.bind(q, k, v, **kwargs)
        observed.update(kwargs)
        assert all(value.dtype == torch.bfloat16 for value in (q, k, v))
        return q.clone()
    monkeypatch.setattr(flashinfer, 'single_prefill_with_kv_cache', call)
    q, k, v, metadata = tensors()
    assert torch.equal(probe.candidate_runner(q, k, v, metadata)(), q)
    assert observed['sm_scale'] == 1. and observed['causal'] is True
    assert observed['window_left'] == 511 and observed['pos_encoding_mode'] == 'NONE'
    assert observed['use_fp16_qk_reduction'] is False and observed['backend'] == 'fa2'
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('gpu', [1, 5, 6])
def test_operation_launcher_rejects_unadmitted_GPU_before_Docker(gpu, tmp_path):
    with pytest.raises(ValueError, match='GPU0 orGPU2'):
        probe.run(dict(gpu=gpu), tmp_path)


@pytest.mark.parametrize('value', ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
    'c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'C919CC4D-DF44-8633-7870-F4F1AC6B21E4',
    UUID('c919cc4d-df44-8633-7870-f4f1ac6b21e4')])
def test_device_identity_compares_UUID_bits_across_text_representations(value):
    properties = SimpleNamespace(uuid=value, major=12, minor=0)
    assert probe.validate_device_identity(properties, 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4') == 'c919cc4d-df44-8633-7870-f4f1ac6b21e4'


@pytest.mark.parametrize('value,capability', [
    ('GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', (12, 0)),
    ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', (9, 0)), ('invalid', (12, 0))])
def test_device_identity_still_rejects_foreign_UUID_architecture_or_malformed_text(value, capability):
    properties = SimpleNamespace(uuid=value, major=capability[0], minor=capability[1])
    with pytest.raises(ValueError):
        probe.validate_device_identity(properties, 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4')
