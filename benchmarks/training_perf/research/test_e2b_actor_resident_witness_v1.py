"""CPU-only resident-buffer gates; no vLLM import or model/GPU initialization."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

import e2b_actor_resident_witness_v1 as witness


class BufferChecks(unittest.TestCase):
    def setUp(self):
        # Small represented matrices keep the same35q/15v and fused-slot layout.
        config = {"layer_types": ["sliding_attention"] * 35, "num_hidden_layers": 35,
                  "num_kv_shared_layers": 20, "hidden_size": 4, "num_attention_heads": 2,
                  "num_key_value_heads": 1, "head_dim": 2, "global_head_dim": 4}
        self.weights = {name: torch.full(shape, .125, dtype=torch.bfloat16)
                        for name, shape in witness.expected_shapes(config).items()}
        modules = {}
        for index in range(35):
            target = "qkv_proj" if index < 15 else "q_proj"
            stem = f"language_model.model.layers.{index}.self_attn."
            slices = ["q_proj", "k_proj", "v_proj"] if index < 15 else ["q_proj"]
            stacks = {"A": [], "B": []}
            for projection in slices:
                prefix = stem.replace("language_model.model.", "base_model.model.model.language_model.") + projection
                for kind in stacks:
                    key = prefix + f".lora_{kind}.weight"
                    shape = self.weights[key].shape if key in self.weights else ((32, 4) if kind == "A" else (2, 32))
                    value = torch.zeros((1, 1, *shape), dtype=torch.bfloat16)
                    if key in self.weights:
                        value[0, 0] = self.weights[key] * (2 if kind == "B" else 1)
                    stacks[kind].append(value)
            modules[stem + target] = SimpleNamespace(tp_size=1, lora_a_stacked=stacks["A"], lora_b_stacked=stacks["B"])
        self.manager = SimpleNamespace(_active_adapters={7: None}, _registered_adapters={7: object()},
                                       lora_index_to_id=[7], modules=modules)

    def check(self, **kwargs):
        return witness.check_buffers(self.manager, self.weights, adapter_id=7, require_cuda=False, **kwargs)

    def test_fused_scaling_and_cpu_witness_scope(self):
        result = self.check()
        self.assertEqual(result["adapter_projection_count"], 50)
        self.assertFalse(result["actual_adapter_bytes_loaded"])
        self.assertFalse(result["actual_nonzero_B_bytes_loaded"])
        self.assertFalse(result["sampler_witness"])

    def test_cpu_cannot_earn_runtime_witness(self):
        with self.assertRaisesRegex(ValueError, "CUDA buffers"):
            witness.check_buffers(self.manager, self.weights, adapter_id=7)

    def test_missing_adapter_rejected(self):
        self.manager._active_adapters.clear()
        with self.assertRaisesRegex(ValueError, "not active"):
            self.check()

    def test_incorrect_loaded_B_scaling_rejected(self):
        next(iter(self.manager.modules.values())).lora_b_stacked[0][0, 0, 0, 0] = .125
        with self.assertRaisesRegex(ValueError, "Resident bytes differ"):
            self.check()

    def test_undesired_K_slice_rejected(self):
        next(iter(self.manager.modules.values())).lora_b_stacked[1][0, 0, 0, 0] = .25
        with self.assertRaisesRegex(ValueError, "Resident bytes differ"):
            self.check()

    def test_unobserved_export_rejected(self):
        self.manager.modules.pop("language_model.model.layers.34.self_attn.q_proj")
        with self.assertRaisesRegex(ValueError, "never observed"):
            self.check()

    def test_unused_packed_MLP_slices_are_zero(self):
        module = SimpleNamespace(tp_size=1,
            lora_a_stacked=[torch.zeros((1, 1, 32, 4), dtype=torch.bfloat16) for _ in range(2)],
            lora_b_stacked=[torch.zeros((1, 1, 8, 32), dtype=torch.bfloat16) for _ in range(2)])
        self.manager.modules["language_model.model.layers.0.mlp.gate_up_proj"] = module
        self.assertEqual(self.check()["adapter_projection_count"], 50)
        module.lora_b_stacked[1][0, 0, 0, 0] = .25
        with self.assertRaisesRegex(ValueError, "Resident bytes differ"):
            self.check()

    def test_actual_shape_contract_matches_core(self):
        path = Path(__file__).with_name("e2b-grpo-full-cycle-entry-v2.py")
        spec = importlib.util.spec_from_file_location("_resident_core", path)
        core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
        config = json.loads((witness.BASE / "config.json").read_text())["text_config"]
        actual = {name: list(shape) for name, shape in witness.expected_shapes(config).items()}
        self.assertEqual(actual, core.expected_actor_shapes(config))


if __name__ == "__main__":
    unittest.main()
