"""CPU-only hybrid-cache parity on the proposed root-policy forward adapter."""

from pathlib import Path
import sys

import torch
from torch import nn
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import same_engine_cache_probe as probe


class FakeDist:
    def broadcast_object_list(self, selected, src):
        assert src == 0 and selected[0] is not None


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = Gemma4TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
            attention_k_eq_v=True,
            per_layer_config={1: {"head_dim": 8, "num_key_value_heads": 2}},
            hidden_size_per_layer_input=0, final_logit_softcapping=30.0)
        self.config._attn_implementation = "sdpa"
        self.text_model = Gemma4TextModel(self.config)
        self.lm_head = nn.Linear(32, 64, bias=False)
        self.lm_head.weight = self.text_model.embed_tokens.weight
        self.lora_b = []
        for layer in self.text_model.layers:
            for name in ("q_proj", "v_proj"):
                original = getattr(layer.self_attn, name)
                if not isinstance(original, nn.Linear):
                    continue
                module = nn.Module()
                module.base_layer = original
                module.lora_A = nn.Linear(original.in_features, 32, bias=False)
                module.lora_B = nn.Linear(32, original.out_features, bias=False)
                nn.init.zeros_(module.lora_B.weight)
                module.forward = lambda x, part=module: (part.base_layer(x) +
                    part.lora_B(part.lora_A(x.float())).to(x.dtype) * 2)
                setattr(layer.self_attn, name, module)
                self.lora_b.append(module.lora_B.weight)

    def forward(self, input_ids):
        return self.text_model(input_ids=input_ids, use_cache=False).last_hidden_state


def test_crosses_sliding_window_with_zero_and_nonzero_rank32_lora():
    torch.manual_seed(7)
    policy = TinyPolicy().eval()
    probe.install_cache_forward(policy)
    prompt = torch.arange(8).remainder(64).unsqueeze(0)
    previous_scores = None
    for nonzero in (False, True):
        with torch.no_grad():
            for parameter in policy.lora_b:
                parameter.fill_(.01 if nonzero else 0.0)
            ids, cached_ids, raw, cached, cache, distribution = probe.paired_sample(
                policy, prompt, 13, 0, FakeDist())
        result = probe.comparison(ids, cached_ids, raw, cached)
        assert result["passed"], result
        assert result["max_absolute_nats"] < 1e-4, result
        assert cache.is_sliding == [True, False]
        assert [layer.keys.shape[-2] for layer in cache.layers] == [3, 9]
        assert cache.get_seq_length() == 9
        if previous_scores is not None:
            assert any(abs(a - b) > 1e-6 for a, b in zip(raw, previous_scores))
            assert (distribution - previous_distribution).abs().max().item() > 1e-4
        previous_scores = raw
        previous_distribution = distribution
