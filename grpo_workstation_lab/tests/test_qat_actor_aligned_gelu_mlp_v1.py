"""Bounded synthetic CPU arithmetic/autograd/storage and real meta topology checks."""

import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_actor_aligned_gelu_mlp_v1 as arithmetic
import qat_bf16_recomputed_policy_v10 as factory
import qat_chunked_activations_policy_v1 as chunks
from qat_recomputed_mlp_policy_v1 import RecomputedMLP
from qat_train import BASE

WITNESSES = []


def tiny_mlp(dtype, trainable=False):
    config = Gemma4TextConfig(hidden_size=8, intermediate_size=32,
        num_hidden_layers=2, num_kv_shared_layers=0, hidden_activation='gelu_pytorch_tanh',
        layer_types=['sliding_attention', 'full_attention'])
    original = Gemma4TextMLP(config, 0).to(dtype=dtype).requires_grad_(trainable)
    return RecomputedMLP(chunks.ChunkedMLP(original))


def reference_chunk(module, inputs):
    """Independent analytic tanh-GELU and linear reference, no candidate calls."""
    gate = F.linear(inputs, module.gate_proj.weight).float()
    up = F.linear(inputs, module.up_proj.weight).float()
    cubic = gate.square() * gate
    gelu = gate * .5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (gate + .044715 * cubic)))
    return F.linear((gelu * up).to(inputs.dtype), module.down_proj.weight)


class GeluControls(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2026100223)
        self.assertFalse(torch.cuda.is_initialized())

    def test_outputs_and_all_gradients_tails_noncontiguous_and_BF16(self):
        for dtype in (torch.float32, torch.bfloat16):
            for trainable in (False, True):
                with self.subTest(dtype=dtype, trainable=trainable):
                    candidate = tiny_mlp(dtype, trainable)
                    reference = copy.deepcopy(candidate)
                    candidate._original_forward = arithmetic.actor_aligned_gelu_forward
                    # A strided last dimension and a 17+17+3 token tail exercise
                    # actual linear input strides and checkpoint recomputation.
                    left = torch.randn(2, 37, 16, dtype=dtype)[..., ::2].requires_grad_()
                    right = left.detach().clone().requires_grad_()
                    self.assertFalse(left.is_contiguous())
                    upstream = torch.randn_like(left)
                    with patch.object(chunks, 'TOKEN_CHUNK', 17):
                        actual = checkpoint(candidate, left, use_reentrant=False)
                        actual.backward(upstream)
                    wanted = torch.cat([reference_chunk(reference, part)
                        for part in right.split(17, dim=-2)], dim=-2)
                    wanted.backward(upstream)
                    tolerance = 2e-6 if dtype == torch.float32 else 0
                    torch.testing.assert_close(actual, wanted, atol=tolerance, rtol=tolerance)
                    torch.testing.assert_close(left.grad, right.grad, atol=tolerance, rtol=tolerance)
                    errors = {'input': float((left.grad.float()-right.grad.float()).abs().max())}
                    for (name, parameter), (other, expected) in zip(candidate.named_parameters(), reference.named_parameters()):
                        self.assertEqual(name, other)
                        if trainable:
                            self.assertIsNotNone(parameter.grad)
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                            torch.testing.assert_close(parameter.grad, expected.grad, atol=tolerance, rtol=tolerance)
                            errors[name] = float((parameter.grad.float()-expected.grad.float()).abs().max())
                        else:
                            self.assertIsNone(parameter.grad)
                    with torch.no_grad(), patch.object(chunks, 'TOKEN_CHUNK', 17):
                        torch.testing.assert_close(candidate(left), wanted, atol=tolerance, rtol=tolerance)
                    WITNESSES.append({'case':'analytic_forward_all_gradients', 'dtype':str(dtype),
                        'synthetic_trainable_MLP':trainable, 'chunk':17, 'sequence':37, 'batch':2,
                        'max_output_error':float((actual.detach().float()-wanted.detach().float()).abs().max()),
                        'max_gradient_error':errors})
        self.assertFalse(torch.cuda.is_initialized())

    def test_single_round_product_rejects_prior_BF16_double_round(self):
        gate = torch.randn(1, 37, 32, dtype=torch.bfloat16)
        up = torch.randn_like(gate)
        module = SimpleNamespace(gate_proj=lambda _:gate, up_proj=lambda _:up, down_proj=lambda value:value)
        got = arithmetic.actor_aligned_gelu_forward(module, gate)
        x = gate.float()
        analytic = (.5*x*(1+torch.tanh(math.sqrt(2/math.pi)*(x+.044715*x.pow(3))))*up.float()).to(gate.dtype)
        torch.testing.assert_close(got, analytic, atol=0, rtol=0)
        previous = F.gelu(gate, approximate='tanh')*up
        changed = int((got != previous).sum())
        self.assertGreater(changed, 0)
        self.assertEqual(got.dtype, gate.dtype)
        WITNESSES.append({'case':'single_round_boundary', 'values':got.numel(),
            'analytic_reference_exact':True, 'prior_double_round_changed_values':changed})

    def test_checkpoint_saved_hooks_and_FP32_temporaries_stay_chunk_bounded(self):
        module = tiny_mlp(torch.bfloat16)
        module._original_forward = arithmetic.actor_aligned_gelu_forward
        chunk, hidden, intermediate = 16, 8, 32
        for length in (65, 129):
            inputs = torch.randn(1, length, hidden, dtype=torch.bfloat16, requires_grad=True)
            upstream = torch.randn_like(inputs)
            excluded = {tensor.untyped_storage()._cdata for tensor in (inputs, upstream, *module.parameters())}
            saved, refs = [], []
            class Ledger(TorchDispatchMode):
                def __init__(self):
                    super().__init__()
                    self.peak_bytes, self.wide_float32_shapes = 0, []
                def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
                    result = operation(*args, **(kwargs or {}))
                    outputs = result if isinstance(result, (tuple, list)) else (result,)
                    for tensor in outputs:
                        if isinstance(tensor, torch.Tensor):
                            refs.append(weakref.ref(tensor))
                            if tensor.dtype == torch.float32 and tensor.ndim == 3 and tensor.shape[-1] == intermediate:
                                self.wide_float32_shapes.append(tuple(tensor.shape))
                    alive = {}
                    for reference in refs:
                        tensor = reference()
                        if tensor is not None:
                            storage = tensor.untyped_storage()
                            if storage._cdata not in excluded: alive[storage._cdata] = storage.nbytes()
                    self.peak_bytes = max(self.peak_bytes, sum(alive.values()))
                    return result
            def pack(tensor):
                saved.append({'shape':tuple(tensor.shape), 'numel':tensor.numel(), 'dtype':str(tensor.dtype)})
                return tensor
            ledger = Ledger()
            with patch.object(chunks, 'TOKEN_CHUNK', chunk), ledger:
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor:tensor):
                    output = checkpoint(module, inputs, use_reentrant=False)
                output.backward(upstream)
            self.assertTrue(ledger.wide_float32_shapes)
            self.assertTrue(all(shape[0] == 1 and shape[1] <= chunk for shape in ledger.wide_float32_shapes))
            self.assertTrue(saved)
            self.assertLessEqual(sum(row['numel'] for row in saved), inputs.numel())
            self.assertTrue(all(row['numel'] == 0 or row['shape'] == tuple(inputs.shape) for row in saved))
            # Allow full hidden output/input-gradient storage plus a generous
            # constant number of chunk-wide FP32 temporaries; no full-wide FFN.
            bound = 8*length*hidden*2 + 16*chunk*intermediate*4
            self.assertLessEqual(ledger.peak_bytes, bound)
            self.assertTrue(torch.isfinite(inputs.grad).all())
            self.assertTrue(bool(inputs.grad.abs().max() > 0))
            self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))
            WITNESSES.append({'case':'saved_hook_and_chunk_storage_bound', 'sequence':length,
                'chunk':chunk, 'observed_peak_noninput_nonparameter_bytes':ledger.peak_bytes,
                'asserted_bound_bytes':bound, 'saved_hook_tensors':saved,
                'max_FP32_intermediate_tokens':max(shape[1] for shape in ledger.wide_float32_shapes)})
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_meta60_rank32_keys_norm_attention_loader_and_rng_unchanged(self):
        policy = factory.previous.make_policy(BASE)
        names = {name:id(parameter) for name,parameter in policy.named_parameters()}
        keys = tuple(policy.state_dict())
        trainable = {name for name,parameter in policy.named_parameters() if parameter.requires_grad}
        norm_forwards = {name:(id(module),type(module).forward) for name,module in policy.named_modules()
            if 'norm' in name and hasattr(module, 'forward')}
        before_rng = torch.get_rng_state().clone()
        previous_attention = policy.config._attn_implementation
        with patch.object(factory.previous, 'make_policy', return_value=policy):
            self.assertIs(factory.make_policy(BASE), policy)
        self.assertEqual(len(policy.text_model.layers), 60)
        self.assertEqual(names, {name:id(parameter) for name,parameter in policy.named_parameters()})
        self.assertEqual(keys, tuple(policy.state_dict()))
        self.assertEqual(trainable, {name for name,parameter in policy.named_parameters() if parameter.requires_grad})
        self.assertEqual(norm_forwards, {name:(id(module),type(module).forward) for name,module in policy.named_modules()
            if 'norm' in name and hasattr(module, 'forward')})
        self.assertEqual(previous_attention, policy.config._attn_implementation)
        self.assertIs(factory.init_policy, factory.previous.init_policy)
        self.assertIs(factory.bf16_lora_forward, factory.previous.bf16_lora_forward)
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        self.assertTrue(all(parameter.is_meta and parameter.dtype == torch.bfloat16 for parameter in policy.parameters()))
        q, v = 0, 0
        for layer in policy.text_model.layers:
            self.assertIs(type(layer.mlp), RecomputedMLP)
            self.assertIs(layer.mlp._original_forward, arithmetic.actor_aligned_gelu_forward)
            for target in ('q_proj','v_proj'):
                projection = getattr(layer.self_attn,target)
                if projection is not None:
                    self.assertEqual(projection.lora_A.weight.shape[0],32)
                    self.assertEqual(projection.lora_B.weight.shape[1],32)
                    self.assertEqual(projection.scaling,2)
                    q += target == 'q_proj'; v += target == 'v_proj'
        self.assertEqual((q,v),(60,50))
        with self.assertRaisesRegex(ValueError,'unchanged recomputed'):
            arithmetic.select_actor_aligned_gelu(policy)
        self.assertFalse(torch.cuda.is_initialized())
        WITNESSES.append({'case':'real_meta_topology', 'layers':60,'rank':32,'alpha':64,
            'q_adapters':q,'v_adapters':v,'state_keys_parameter_identities_norms_attention_loader_RNG_unchanged':True,
            'CUDA_initialized':False,'actual_checkpoint_weights_loaded':False})


if __name__ == '__main__':
    program = unittest.main(exit=False)
    print(json.dumps({'CPU_witnesses':WITNESSES,'CUDA_initialized':torch.cuda.is_initialized()}))
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
