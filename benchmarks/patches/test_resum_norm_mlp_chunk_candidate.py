"""CPU checks for the isolated norm/MLP chunk candidate."""

import unittest

import torch

from resum_norm_mlp_chunk_candidate import install_chunked_norm_mlp


class CandidateTests(unittest.TestCase):
    def test_output_input_gradient_and_state_keys(self):
        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.q_norm = torch.nn.LayerNorm(7)
                self.mlp = torch.nn.Sequential(torch.nn.Linear(7, 13),
                                               torch.nn.GELU(), torch.nn.Linear(13, 7))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(), Layer()])

        torch.manual_seed(7)
        model = Model()
        model.requires_grad_(False)
        state_keys = set(model.state_dict())
        x = torch.randn(2, 11, 7)
        cotangent = torch.randn_like(x)

        def run():
            xx = x.clone().requires_grad_()
            result = xx
            for layer in model.layers:
                result = layer.mlp(layer.self_attn.q_norm(result))
            (result * cotangent).sum().backward()
            return result.detach(), xx.grad

        reference = run()
        install_chunked_norm_mlp(model, chunk_size=4)
        candidate = run()
        self.assertEqual(set(model.state_dict()), state_keys)
        self.assertEqual(len(model._chunked_norm_mlp_modules), 4)
        for actual, expected in zip(candidate, reference):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_frozen_only(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Module()
                layer.self_attn.q_norm = torch.nn.LayerNorm(3)
                layer.mlp = torch.nn.Linear(3, 3)
                self.layers = torch.nn.ModuleList([layer])

        model = Model()
        with self.assertRaisesRegex(ValueError, "frozen"):
            install_chunked_norm_mlp(model)
        model.requires_grad_(False)
        with self.assertRaises(ValueError):
            install_chunked_norm_mlp(model, chunk_size=0)


if __name__ == "__main__":
    unittest.main()
