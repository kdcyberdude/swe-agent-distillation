"""CPU parity checks for the opt-in four-layer checkpoint experiment."""

import sys
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patches"))
from resum_group_checkpoint_candidate import install_group_checkpoint
from resum_group_checkpoint_gate import (four_layer_config_data,
                                         validate_gpu_memory_fraction)


class GroupCheckpointCandidateTests(unittest.TestCase):
    def test_grouped_layers_match_outputs_and_all_parameter_gradients(self):
        for layer_count in (4, 8):
            with self.subTest(layer_count=layer_count):
                self.check_grouped_parity(layer_count)

    def check_grouped_parity(self, layer_count):
        config = Gemma4TextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128,
            num_hidden_layers=layer_count, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, global_head_dim=16, num_global_key_value_heads=2,
            layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * (layer_count // 4),
            sliding_window=32, hidden_size_per_layer_input=0,
            attention_k_eq_v=True)
        config._attn_implementation = "sdpa"
        torch.manual_seed(991)
        reference = Gemma4TextModel(config).train()
        reference.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        ids = torch.randint(3, config.vocab_size, (1, 24))
        output = reference(input_ids=ids, use_cache=False).last_hidden_state
        output.square().mean().backward()
        grads = {name: p.grad.clone() for name, p in reference.named_parameters()
                 if p.grad is not None}

        for inner in (True, False):
            candidate = Gemma4TextModel(config).train()
            candidate.load_state_dict(reference.state_dict())
            candidate.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            calls = []
            for layer in candidate.layers:
                original = layer._gradient_checkpointing_func
                def counted(function, *args, _original=original, **kwargs):
                    calls.append("inner")
                    return _original(function, *args, **kwargs)
                layer._gradient_checkpointing_func = counted
            install_group_checkpoint(candidate, inner_checkpoints=inner,
                                     invocation=calls.append)
            actual = candidate(input_ids=ids, use_cache=False).last_hidden_state
            actual.square().mean().backward()
            torch.testing.assert_close(actual, output, rtol=1e-5, atol=1e-5)
            self.assertEqual(set(grads), {name for name, p in candidate.named_parameters()
                                          if p.grad is not None})
            for name, p in candidate.named_parameters():
                if name in grads:
                    torch.testing.assert_close(p.grad, grads[name], rtol=1e-4, atol=1e-5)
            self.assertGreaterEqual(calls.count("group"), layer_count // 4)
            self.assertEqual(calls.count("inner") > 0, inner)
            self.assertEqual([layer.gradient_checkpointing for layer in candidate.layers],
                             [inner] * layer_count)

    def test_requires_original_inner_checkpoints(self):
        config = Gemma4TextConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                                  num_hidden_layers=4, num_attention_heads=2,
                                  num_key_value_heads=1, head_dim=16,
                                  global_head_dim=16, num_global_key_value_heads=1,
                                  layer_types=["sliding_attention"] * 4,
                                  hidden_size_per_layer_input=0)
        model = Gemma4TextModel(config)
        with self.assertRaisesRegex(ValueError, "original per-layer checkpoints"):
            install_group_checkpoint(model)

    def test_actual_checkpoint_four_layer_config_and_metadata(self):
        base = Path(__file__).resolve().parents[2] / "models" / "gemma-4-31b-it"
        source = AutoConfig.from_pretrained(base).text_config
        data = four_layer_config_data(source)
        self.assertEqual(data["num_hidden_layers"], 4)
        self.assertEqual(data["layer_types"], source.layer_types[2:6])
        self.assertTrue(all(0 <= int(index) < 4
                            for index in data.get("per_layer_config", {})))
        config = Gemma4TextConfig.from_dict(data)
        with torch.device("meta"):
            model = Gemma4TextModel(config)
        index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
        for name in model.state_dict():
            if name.endswith("layer_scalar"):
                continue
            parts = name.split(".", 2)
            original = (f"layers.{int(parts[1]) + 2}.{parts[2]}"
                        if parts[0] == "layers" else name)
            self.assertIn("model.language_model." + original, index)

    def test_per_layer_override_indices_are_remapped(self):
        base = Path(__file__).resolve().parents[2] / "models" / "gemma-4-31b-it"
        real = AutoConfig.from_pretrained(base).text_config
        data = real.to_dict()
        data["per_layer_config"] = {"5": {"head_dim": 512},
                                    "11": {"head_dim": 512}}
        source = SimpleNamespace(layer_types=real.layer_types,
                                 num_kv_shared_layers=real.num_kv_shared_layers,
                                 hidden_size_per_layer_input=real.hidden_size_per_layer_input,
                                 to_dict=lambda: data)
        self.assertEqual(four_layer_config_data(source)["per_layer_config"],
                         {"3": {"head_dim": 512}})

    def test_gate_allows_explicit_three_quarter_gpu_fraction(self):
        self.assertEqual(validate_gpu_memory_fraction(0.75), 0.75)
        with self.assertRaisesRegex(ValueError, "at most 0.8"):
            validate_gpu_memory_fraction(0.81)


if __name__ == "__main__":
    unittest.main()
