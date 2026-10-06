"""One FP32 GELU/up product rounding inside the existing recomputed MLP chunks."""

from torch.nn import functional as F
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP

from qat_recomputed_mlp_policy_v1 import RecomputedMLP


def actor_aligned_gelu_forward(self, inputs):
    gate, up = self.gate_proj(inputs), self.up_proj(inputs)
    product = (F.gelu(gate.float(), approximate='tanh') * up.float()).to(gate.dtype)
    return self.down_proj(product)


def select_actor_aligned_gelu(policy):
    for layer in policy.text_model.layers:
        if (type(layer.mlp) is not RecomputedMLP
                or layer.mlp._original_forward is not Gemma4TextMLP.forward
                or layer.mlp.config.hidden_activation != 'gelu_pytorch_tanh'):
            raise ValueError('unchanged recomputed tanh-GELU text MLP required')
    for layer in policy.text_model.layers:
        layer.mlp._original_forward = actor_aligned_gelu_forward
    return policy
