"""Exercise real checkpoint replay, cache hits and unchanged input gradients."""
from types import SimpleNamespace
import json

import torch
from torch.utils.checkpoint import checkpoint

from selective_checkpointing import configure


def test_frozen_mlp_cache_reuses_products_and_preserves_gradients():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP

    config = Gemma4TextConfig(hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_kv_shared_layers=0)
    mlp = Gemma4TextMLP(config, 0).requires_grad_(False)
    text = SimpleNamespace(config=config, layers=[SimpleNamespace(mlp=mlp)])
    x = torch.randn(1, 7, 16, requires_grad=True)
    reference = mlp(x)
    reference.square().sum().backward()
    reference_gradient = x.grad.clone()
    x.grad = None
    contexts, metadata = configure(text, "mlp_small")
    cached = checkpoint(mlp, x, use_reentrant=False, context_fn=contexts)
    cached.square().sum().backward()
    assert torch.equal(reference, cached)
    assert torch.equal(reference_gradient, x.grad)
    assert metadata["counts"]["saved_calls"] == 3
    assert metadata["counts"]["reused_calls"] >= 2
    assert metadata["counts"]["avoided_matrix_flops"] > 0
    assert json.loads(json.dumps(metadata))["layer_indices"] == [0]
