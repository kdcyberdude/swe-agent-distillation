"""CPU parity checks for the unapplied LoRA chunk candidate."""

import unittest

import torch

from resum_lora_chunk_candidate import chunked_delta, install_chunked_lora


class ChunkedDeltaTests(unittest.TestCase):
    def test_outputs_and_all_gradients(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(71)
                x = torch.randn(2, 11, 17, dtype=dtype)
                a = torch.randn(5, 17, dtype=torch.float32) * 0.1
                b = torch.randn(23, 5, dtype=torch.float32) * 0.1
                cotangent = torch.randn(2, 11, 23, dtype=dtype)

                def run(chunk_size):
                    xx = x.detach().clone().requires_grad_()
                    aa = a.detach().clone().requires_grad_()
                    bb = b.detach().clone().requires_grad_()
                    if chunk_size:
                        result = chunked_delta(xx, aa, bb, 2.0, chunk_size)
                    else:
                        result = ((xx.float() @ aa.T) @ bb.T * 2.0).to(dtype)
                    (result * cotangent).sum().backward()
                    return result.detach(), xx.grad, aa.grad, bb.grad

                reference = run(None)
                for chunk_size in (1, 4, 16):
                    candidate = run(chunk_size)
                    for actual, expected in zip(candidate, reference):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    def test_frozen_input_and_validation(self):
        x = torch.ones(1, 3, 4, dtype=torch.bfloat16)
        a = torch.ones(2, 4, requires_grad=True)
        b = torch.ones(6, 2, requires_grad=True)
        chunked_delta(x, a, b, 2.0, 2).sum().backward()
        self.assertIsNotNone(a.grad)
        self.assertIsNotNone(b.grad)
        with self.assertRaises(ValueError):
            chunked_delta(x, a, b, 2.0, 0)

    def test_installer_preserves_state_keys_and_covers_wrapped_projections(self):
        class LoRA(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base_layer = torch.nn.Linear(4, 6)
                self.lora_A = torch.nn.Linear(4, 2, bias=False)
                self.lora_B = torch.nn.Linear(2, 6, bias=False)
                self.scaling = 2.0

            def forward(self, x):
                return self.base_layer(x) + self.lora_B(self.lora_A(x.float())).to(x.dtype) * self.scaling

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.q_proj = LoRA()
                self.self_attn.v_proj = LoRA()

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.text_model = torch.nn.Module()
                self.text_model.layers = torch.nn.ModuleList([Layer(), Layer()])

        policy = Policy()
        keys = set(policy.state_dict())
        x = torch.randn(1, 5, 4)
        reference = policy.text_model.layers[0].self_attn.q_proj(x)
        install_chunked_lora(policy, chunk_size=3)
        self.assertEqual(policy._chunked_lora_delta_count, 4)
        self.assertEqual(set(policy.state_dict()), keys)
        torch.testing.assert_close(policy.text_model.layers[0].self_attn.q_proj(x), reference)
        policy.text_model.layers[1].self_attn.q_proj = torch.nn.Linear(4, 6)
        with self.assertRaisesRegex(TypeError, "Incomplete trainer LoRA"):
            install_chunked_lora(policy)


if __name__ == "__main__":
    unittest.main()
