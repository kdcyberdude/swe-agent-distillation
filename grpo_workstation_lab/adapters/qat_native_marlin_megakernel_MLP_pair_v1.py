"""DISABLED, unwired same-CTA gate/up input-VJP integration for original MLPs.

The caller owns immutable CPU backing, cache and norm/finally release. Native
FW stays gate then up; original FP32 GELU/down/nonreentrant checkpoints stay.
Actual CUDA engine/add bytes, full-model gradients, capacity and speed are held.
"""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import torch
import persistent_MLP_input_vjp_megakernel_v5 as kernel
import qat_native_marlin_paired_MLP_forward_v1 as pair_checks
from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward

original, shared, require = pair_checks.original, pair_checks.shared, pair_checks.require
for _module, _sha in ((kernel, '102e5dcfa8cf863ac9e6b20914ef6baa452d8df7ea07334512034a921eaf90dd'),
        (pair_checks, '356ad780a42155ec5f91fef9b72ea03d07c69d5f0dc2f7fb205ecf4ebd4b923f')):
    require(hashlib.sha256(Path(_module.__file__).read_bytes()).hexdigest() == _sha,
        'Exact reviewed optional kernel and operand checks required')
ENABLED_BY_DEFAULT = False
_NATIVE_FORWARD, _PAIR_VJP = shared.shared_native_forward, kernel.input_vjp_pair


def make_megakernel_mlp_forward(cache, prepared_provider, *, enabled=ENABLED_BY_DEFAULT):
    require(type(enabled) is bool and isinstance(cache, original.MLPDenseCache)
        and callable(prepared_provider), 'Explicit Boolean and caller-owned original cache/provider required')
    if not enabled:
        return actor_aligned_gelu_forward
    separate = original.make_mlp_cached_native_vjp(cache)

    class JointFrozenPair(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, gate_weight, up_weight, gate_spec, up_spec):
            pair_checks.checked_pair(inputs, gate_weight, up_weight, gate_spec, up_spec)
            ctx._gate_spec, ctx._up_spec = copy.deepcopy(gate_spec), copy.deepcopy(up_spec)
            ctx._input_shape = tuple(inputs.shape)
            ctx.set_materialize_grads(False)
            if ctx.needs_input_grad[0]:
                ctx.save_for_backward(gate_weight, up_weight)
            return (_NATIVE_FORWARD(inputs, gate_spec, prepared_provider),
                _NATIVE_FORWARD(inputs, up_spec, prepared_provider))

        @staticmethod
        def backward(ctx, gate_grad, up_grad):
            if not ctx.needs_input_grad[0] or gate_grad is up_grad is None:
                return (None,) * 5
            gate_weight, up_weight = ctx.saved_tensors
            grads = (gate_grad, up_grad)
            require(all(value is None or value.dtype == torch.bfloat16
                and tuple(value.shape) == (*ctx._input_shape[:-1], gate_weight.shape[0])
                for value in grads), 'Separate original full BF16 gate/up cotangents required')
            if gate_grad is None or up_grad is None:
                index = int(gate_grad is None)
                weight, spec = (up_weight, ctx._up_spec) if index else (gate_weight, ctx._gate_spec)
                single = SimpleNamespace(needs_input_grad=(True,), saved_tensors=(weight,), _mlp_dense_spec=spec)
                return (separate.backward(single, grads[index])[0], None, None, None, None)
            require(gate_grad.device == up_grad.device and not torch.is_grad_enabled(),
                'Same-device first-order pair only; higher-order candidate is unqualified')
            gate_dense = cache.stage(gate_weight, ctx._gate_spec, gate_grad.device)
            up_dense = cache.stage(up_weight, ctx._up_spec, up_grad.device)
            # Flatten/copy layouts only: no cotangent arithmetic or shared A.
            result = _PAIR_VJP(gate_grad.reshape(-1, gate_weight.shape[0]).contiguous(),
                up_grad.reshape(-1, up_weight.shape[0]).contiguous(), gate_dense, up_dense, enabled=True)
            gradient = result[2].reshape(ctx._input_shape)
            return gradient, None, None, None, None

    tree = ast.parse(inspect.getsource(actor_aligned_gelu_forward))
    assignment = tree.body[0].body[0]
    require(ast.unparse(assignment) == 'gate, up = (self.gate_proj(inputs), self.up_proj(inputs))',
        'Only the exact original gate then up assignment may change')
    assignment.value = ast.parse('_pair(inputs, self.gate_proj.weight, self.up_proj.weight, '
        'self.gate_proj._actor_native_marlin_spec, self.up_proj._actor_native_marlin_spec)', mode='eval').body
    namespace = {**actor_aligned_gelu_forward.__globals__, '_pair': JointFrozenPair.apply}
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    return namespace['actor_aligned_gelu_forward']
