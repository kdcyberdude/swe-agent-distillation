"""Structural gradient proof; BF16 numerical qualification remains separate."""
import importlib.util
from pathlib import Path

import pytest


def tiny_model(torch, backend):
    from transformers import Gemma4TextConfig, Gemma4TextModel
    torch.manual_seed(61017)
    config = Gemma4TextConfig(vocab_size=64, vocab_size_per_layer_input=64,
        hidden_size=32, intermediate_size=64, num_hidden_layers=35,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        hidden_size_per_layer_input=8, num_kv_shared_layers=20,
        sliding_window=8, max_position_embeddings=128, use_cache=False,
        use_double_wide_mlp=True,
        layer_types=['full_attention' if i % 5 == 4 else 'sliding_attention' for i in range(35)])
    config._attn_implementation = backend
    # Double GEMMs isolate missing gradient paths from sequence-shape-dependent
    # FP32 reduction rounding. Keep Gemma's native FP32 normalization unchanged.
    return Gemma4TextModel(config).double()


def load_binding():
    spec = importlib.util.spec_from_file_location('gspo_shared_queries',
        Path(__file__).parent / 'small_gspo/shared_queries.py')
    binding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(binding)
    return binding


@pytest.mark.parametrize('checkpointed', [False, True])
@pytest.mark.parametrize('backend', ['eager', 'sdpa'])
def test_shared_kv_suffix_preserves_outputs_and_all_parameter_gradients(checkpointed, backend):
    import torch
    model = tiny_model(torch, backend).train()
    if checkpointed:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    tokens = torch.randint(3, 64, (1, 23))
    start = 16  # Includes the final prompt position predicting the first action.
    incoming = torch.randn(1, tokens.shape[1] - start, model.config.hidden_size).double()
    native = model(tokens).last_hidden_state[:, start:]
    (native * incoming).sum().backward()
    expected = {n: None if p.grad is None else p.grad.detach().clone()
                for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    state, restore = load_binding().install(torch, model)
    try:
        state.update(enabled=True, start=start)
        selected = model(tokens).last_hidden_state
        (selected * incoming).sum().backward()
        torch.testing.assert_close(selected, native, atol=2e-6, rtol=2e-5)
        for name, parameter in model.named_parameters():
            if expected[name] is None:
                assert parameter.grad is None, name
            else:
                torch.testing.assert_close(parameter.grad, expected[name], atol=2e-5, rtol=2e-4,
                    msg=lambda message: name + ': ' + message)
        assert state['calls'] >= 20
    finally:
        restore()
    assert state['restored']
    assert all(not layer._forward_pre_hooks for layer in model.layers)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('batch', [1, 2])
@pytest.mark.parametrize('backend', ['eager', 'sdpa'])
def test_prefill_last_query_preserves_native_cache_and_next_decode(batch, backend):
    import torch
    from transformers import StaticCache
    model = tiny_model(torch, backend).eval()
    tokens = torch.randint(3, 64, (batch, 23))
    next_token = torch.randint(3, 64, (batch, 1))
    native_cache = StaticCache(config=model.config, max_cache_len=31)
    selected_cache = StaticCache(config=model.config, max_cache_len=31)
    with torch.no_grad():
        native = model(tokens, past_key_values=native_cache, use_cache=True).last_hidden_state[:, -1:]
        state, restore = load_binding().install(torch, model, prefill=True)
        try:
            state['enabled'] = True
            selected = model(tokens, past_key_values=selected_cache, use_cache=True).last_hidden_state
            torch.testing.assert_close(selected, native, atol=2e-6, rtol=2e-5)
            assert state['calls'] == 20
            for a, b in zip(native_cache.layers, selected_cache.layers, strict=True):
                torch.testing.assert_close(a.keys, b.keys, atol=0, rtol=0)
                torch.testing.assert_close(a.values, b.values, atol=0, rtol=0)
                assert a.get_seq_length() == b.get_seq_length() == 23
            state['enabled'] = False
            native_next = model(next_token, past_key_values=native_cache, use_cache=True).last_hidden_state
            state['enabled'] = True
            selected_next = model(next_token, past_key_values=selected_cache, use_cache=True).last_hidden_state
            torch.testing.assert_close(selected_next, native_next, atol=0, rtol=0)
            assert state['calls'] == 20  # One-token decode stays native.
        finally:
            restore()
    assert all(not layer._forward_pre_hooks for layer in model.layers)
    assert not torch.cuda.is_initialized()
