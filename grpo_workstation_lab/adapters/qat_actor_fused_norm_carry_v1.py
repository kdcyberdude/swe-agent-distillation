"""Explicit actor row-stat carry and bounded terminal FP32 norm candidate."""

import ast
import inspect
import textwrap
from types import FunctionType, MethodType

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm, Gemma4TextDecoderLayer, Gemma4TextModel
from qat_actor_fused_norm_residual_v1 import fp32_rms, pre_ff_fused

TOKEN_CHUNK = 1024
PP_STARTS = (0, 20, 40)
PP_ENDS = (19, 39, 59)
CARRY_PRODUCERS = tuple(i for i in range(60) if i not in PP_ENDS)


def input_norm_chunk(layer, hidden, mean_square):
    result = hidden.float() * torch.rsqrt(mean_square + layer.input_layernorm.eps)
    return (result * layer.input_layernorm.weight.float()).to(hidden.dtype)


def input_norm_with_carry(layer, hidden, mean_square):
    if layer.layer_idx in PP_STARTS:
        if mean_square is not None:
            raise ValueError('Actor PP start requires reset row stat')
        return layer.input_layernorm(hidden)
    if (not isinstance(mean_square, torch.Tensor) or mean_square.shape != hidden.shape[:-1] + (1,)
            or mean_square.dtype != torch.float32 or mean_square.device != hidden.device):
        raise ValueError('Explicit differentiable FP32 per-row stat required')
    pieces = []
    for h, v in zip(hidden.split(TOKEN_CHUNK, dim=-2), mean_square.split(TOKEN_CHUNK, dim=-2)):
        pieces.append(checkpoint(input_norm_chunk, layer, h, v, use_reentrant=False, preserve_rng_state=False)
                      if torch.is_grad_enabled() else input_norm_chunk(layer, h, v))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-2)


def post_ff_carry_chunk(layer, attention, residual, mlp, emit_stat, final_norm):
    combined = fp32_rms(attention, layer.post_attention_layernorm) + residual.float()
    result = (fp32_rms(mlp, layer.post_feedforward_layernorm) + combined) * layer.layer_scalar.float()
    if final_norm is not None:
        # Actual PP2 terminal kernel uses this FP32 numerator and variance,
        # rather than reloading the BF16 intermediate used at other boundaries.
        return fp32_rms(result, final_norm).to(mlp.dtype), None
    return result.to(mlp.dtype), result.square().mean(-1, keepdim=True) if emit_stat else None


def post_ff_with_carry(layer, attention, residual, mlp, *, emit_stat, final_norm=None):
    hidden, stats = [], []
    for a, r, m in zip(attention.split(TOKEN_CHUNK, dim=-2), residual.split(TOKEN_CHUNK, dim=-2),
                       mlp.split(TOKEN_CHUNK, dim=-2)):
        value, stat = (checkpoint(post_ff_carry_chunk, layer, a, r, m, emit_stat, final_norm,
                                use_reentrant=False, preserve_rng_state=False)
                       if torch.is_grad_enabled() else post_ff_carry_chunk(layer, a, r, m, emit_stat, final_norm))
        hidden.append(value)
        if stat is not None:
            stats.append(stat)
    value = hidden[0] if len(hidden) == 1 else torch.cat(hidden, dim=-2)
    stat = (stats[0] if len(stats) == 1 else torch.cat(stats, dim=-2)) if stats else None
    return value, stat, final_norm is not None


def finish_binding(layer_index, final_norm):
    # The module lives only in the closure; its normal owner remains the text
    # model, and assign=True loading replaces the weight on that same module.
    def finish(layer, attention, residual, mlp):
        return post_ff_with_carry(layer, attention, residual, mlp,
                                  emit_stat=layer_index in CARRY_PRODUCERS, final_norm=final_norm)
    return finish


def compile_binding(original, tree, additions):
    scope, local = {**inspect.unwrap(original).__globals__, **additions}, {}
    decorators = tree.body[0].decorator_list
    if decorators and [node.id if isinstance(node, ast.Name) else None for node in decorators] != [
            'merge_with_config_defaults', 'capture_outputs', 'auto_docstring']:
        raise ValueError('Exact installed model decorators required')
    tree.body[0].decorator_list = []
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), scope, local)
    bound = local['forward']
    bound.__name__, bound.__qualname__, bound.__module__, bound.__doc__ = (
        original.__name__, original.__qualname__, original.__module__, original.__doc__)
    # The documentation decorator ran in the original class definition. Its
    # expanded doc is preserved; reapply both runtime decorators after restoring
    # the class-qualified function metadata.
    for decorator in reversed(decorators[:-1]):
        bound = scope[decorator.id](bound)
    return bound


def decoder_binding():
    original = Gemma4TextDecoderLayer.forward
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn = tree.body[0]
    expected = ast.parse('''hidden_states = self.input_layernorm(hidden_states)
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = residual + hidden_states
residual = hidden_states
hidden_states = self.pre_feedforward_layernorm(hidden_states)
hidden_states = self.post_feedforward_layernorm(hidden_states)
hidden_states = residual + hidden_states
hidden_states *= self.layer_scalar
return hidden_states''').body
    same = lambda a, b: ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    picked = [fn.body[i] for i in (1, 3, 4, 5, 6, 9, 10, 12, 13)]
    if len(fn.body) != 14 or not all(same(a, b) for a, b in zip(picked, expected)):
        raise ValueError('Exact installed decoder norm/residual AST required')
    # First two arguments retain their original positions. The private third
    # argument is positional so HF reentrant checkpointing tracks its gradient.
    fn.args.args.insert(3, ast.arg(arg='_actor_mean_square'))
    fn.args.defaults.insert(1, ast.Constant(None))
    input_norm = ast.parse('hidden_states = _actor_input_norm(self, hidden_states, _actor_mean_square)').body
    first = ast.parse('''_actor_attention_output = hidden_states
hidden_states = _actor_pre_ff(self, _actor_attention_output, residual)''').body
    last = ast.parse('''hidden_states, _actor_output_stat, _actor_final_done = _actor_finish(self, _actor_attention_output, residual, hidden_states)
return hidden_states, _actor_output_stat, _actor_final_done''').body
    fn.body = fn.body[:1] + input_norm + fn.body[2:3] + first + fn.body[7:9] + fn.body[11:12] + last
    return compile_binding(original, tree, {'_actor_input_norm': input_norm_with_carry,
                                           '_actor_pre_ff': pre_ff_fused})


def model_binding():
    original = Gemma4TextModel.forward
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn = tree.body[0]
    loops = [node for node in fn.body if isinstance(node, ast.For)
             and isinstance(node.target, ast.Tuple) and [n.id for n in node.target.elts] == ['i', 'decoder_layer']]
    if len(loops) != 1:
        raise ValueError('Exact installed decoder loop required')
    loop = loops[0]
    expected = ast.parse('''for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
    per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
    hidden_states = decoder_layer(hidden_states, per_layer_input, shared_kv_states=shared_kv_states,
        position_embeddings=position_embeddings[self.config.layer_types[i]],
        attention_mask=causal_mask_mapping[self.config.layer_types[i]], position_ids=position_ids,
        past_key_values=past_key_values, **kwargs)''').body[0]
    if ast.dump(loop, include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise ValueError('Exact installed decoder loop arguments required')
    position = fn.body.index(loop)
    if ast.dump(fn.body[position+1], include_attributes=False) != ast.dump(
            ast.parse('hidden_states = self.norm(hidden_states)').body[0], include_attributes=False):
        raise ValueError('Exact installed final norm required')
    loop.body[1].targets = [ast.Tuple(elts=[ast.Name(id=n, ctx=ast.Store())
                                         for n in ('hidden_states', '_actor_mean_square', '_actor_final_done')], ctx=ast.Store())]
    loop.body[1].value.args.append(ast.Name(id='_actor_mean_square', ctx=ast.Load()))
    initial = ast.parse('_actor_mean_square = None\n_actor_final_done = False').body
    final_guard = ast.parse('''if not _actor_final_done or _actor_mean_square is not None:
    raise ValueError('Explicit completed terminal FP32 norm required')''').body
    fn.body = fn.body[:position] + initial + [loop] + final_guard + fn.body[position+2:]
    return compile_binding(original, tree, {})


carry_decoder_forward = decoder_binding()
carry_model_forward = model_binding()


def select_actor_fused_norm_carry(policy):
    model = policy.text_model
    if (type(model) is not Gemma4TextModel or model.forward.__func__ is not Gemma4TextModel.forward
            or len(model.layers) != 60 or model.config.num_hidden_layers != 60
            or model.hidden_size_per_layer_input):
        raise ValueError('Unchanged actual 60-layer dense text model required')
    norms = [model.norm]
    for index, layer in enumerate(model.layers):
        if (type(layer) is not Gemma4TextDecoderLayer or layer.layer_idx != index
                or layer.forward.__func__ is not Gemma4TextDecoderLayer.forward
                or layer.enable_moe_block or layer.hidden_size_per_layer_input or layer.layer_scalar.numel() != 1):
            raise ValueError('Exact original dense decoder and global layer index required')
        norms.extend(getattr(layer, name) for name in ('input_layernorm', 'post_attention_layernorm',
                     'pre_feedforward_layernorm', 'post_feedforward_layernorm'))
    if any(not isinstance(norm, Gemma4RMSNorm) or not norm.with_scale or norm.eps != 1e-6 for norm in norms):
        raise ValueError('Actual direct-scale norm modules required')
    for index, layer in enumerate(model.layers):
        bound = FunctionType(carry_decoder_forward.__code__,
                             {**carry_decoder_forward.__globals__,
                              '_actor_finish': finish_binding(index, model.norm if index == 59 else None)},
                             carry_decoder_forward.__name__, carry_decoder_forward.__defaults__)
        bound.__kwdefaults__, bound.__annotations__ = carry_decoder_forward.__kwdefaults__, carry_decoder_forward.__annotations__
        layer.forward = MethodType(bound, layer)
    model.forward = MethodType(carry_model_forward, model)
    return policy
