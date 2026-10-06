"""Small CPU checks for q/v export structure."""

import importlib.util
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "adapters/check_nonzero_lora.py"
SPEC = importlib.util.spec_from_file_location("check_nonzero_lora", SOURCE)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class NonzeroLoRACheckTest(unittest.TestCase):
    def test_expected_shapes_omit_full_attention_v(self):
        config = {"hidden_size": 12, "layer_types": ["sliding_attention", "full_attention"],
                  "head_dim": 2, "global_head_dim": 4, "num_attention_heads": 3,
                  "num_key_value_heads": 2, "num_global_key_value_heads": 1,
                  "attention_k_eq_v": True}
        shapes = module.expected_shapes(config, 4)
        self.assertEqual(len(shapes), 6)
        self.assertEqual(shapes[module.PREFIX + "0.self_attn.v_proj.lora_B.weight"], (4, 4))
        self.assertEqual(shapes[module.PREFIX + "1.self_attn.q_proj.lora_B.weight"], (12, 4))
        self.assertFalse(any("1.self_attn.v_proj" in key for key in shapes))

    def test_q0o2_export(self):
        result = module.check()
        self.assertEqual(result["tensor_count"], 220)
        self.assertEqual(result["nonzero_tensor_count"], 220)
        self.assertGreater(result["nonzero_element_count"], 0)


if __name__ == "__main__":
    unittest.main()
