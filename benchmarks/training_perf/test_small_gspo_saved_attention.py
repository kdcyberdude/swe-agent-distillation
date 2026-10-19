"""Shared-KV gradient proof for saving native attention during checkpointing."""
import importlib.util
from pathlib import Path

from test_small_gspo_shared_queries import tiny_model


def test_saved_attention_preserves_shared_kv_outputs_and_all_gradients():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    operation = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
    class CountAttention(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            self.calls += op is operation
            return op(*args, **(kwargs or {}))
    model = tiny_model(torch, 'sdpa').train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    previous = [layer._gradient_checkpointing_func for layer in model.layers]
    tokens = torch.randint(3, 64, (1, 23))
    incoming = torch.randn(1, 7, model.config.hidden_size).double()
    with CountAttention() as native_dispatch:
        native = model(tokens).last_hidden_state[:, 16:]
        (native*incoming).sum().backward()
    expected = {n: None if p.grad is None else p.grad.detach().clone() for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    spec = importlib.util.spec_from_file_location('gspo_saved_attention',
        Path(__file__).parent/'small_gspo/saved_attention.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state, restore = module.install(torch, model, {},
        operation=operation)
    try:
        state['enabled'] = True
        with CountAttention() as selected_dispatch:
            selected = model(tokens).last_hidden_state[:, 16:]
            (selected*incoming).sum().backward()
        torch.testing.assert_close(selected, native, atol=0, rtol=0)
        for name, parameter in model.named_parameters():
            if expected[name] is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, expected[name], atol=0, rtol=0,
                    msg=lambda message: name+': '+message)
        assert state['forward_save_decisions'] == 35
        assert native_dispatch.calls == 70 and selected_dispatch.calls == 35
    finally:
        restore()
    assert state['restored']
    assert all(layer._gradient_checkpointing_func is old for layer, old in zip(model.layers, previous, strict=True))
    assert not torch.cuda.is_initialized()
