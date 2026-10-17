"""Gemma4 E2B single-token graph, independent of any serving integration.

This is executable graph construction, NOT an implemented MPK runtime. A backend
must implement every task before emit() mutates it. CPU fixtures may interpret
this graph; native prefill/cache import and persistent device scheduling are
separate outstanding contracts. We never silently lower attention to Llama.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


@dataclass(frozen=True)
class Task:
    output: str
    op: str
    inputs: tuple
    shape: tuple
    attrs: dict


class Graph:
    def __init__(self):
        self.tasks = []

    def add(self, name, op, inputs, shape, **attrs):
        self.tasks.append(Task(name, op, tuple(inputs), tuple(shape), attrs))
        return name

    def emit(self, backend):
        missing = sorted({t.op for t in self.tasks} - set(backend.operations))
        if missing:
            raise NotImplementedError("Missing exact task implementations: " + ", ".join(missing))
        for task in self.tasks:
            backend.emit(task)
        return backend.finish()


def bind_sources(root):
    root = Path(root)
    files = [root / 'models/gemma-4-E2B-it/config.json']
    base = root / 'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    files += [base / p for p in ('model_executor/models/gemma4.py',
        'transformers_utils/configs/gemma4.py', 'ir/ops/layernorm.py',
        'model_executor/layers/rotary_embedding/gemma4_rope.py',
        'model_executor/layers/activation.py', 'model_executor/layers/logits_processor.py')]
    return {str(p): sha256(p.read_bytes()).hexdigest() for p in files}


def graph(config):
    c = config.get('text_config', config)
    if c.get('enable_moe_block') or c.get('attention_k_eq_v') or c['hidden_activation'] != 'gelu_pytorch_tanh':
        raise ValueError('This graph supports the original dense E2B contract only')
    g = Graph()
    H, L, P = c['hidden_size'], c['num_hidden_layers'], c['hidden_size_per_layer_input']
    first_shared = L - c['num_kv_shared_layers']
    def op(name, typ, inputs, shape, **kw):
        return g.add(name, typ, inputs, shape, **kw)
    def norm(name, x, weight, width):
        return op(name, 'rmsnorm_cast_weight', [x, weight], (next(t.shape for t in g.tasks if t.output == x)), epsilon=c['rms_norm_eps'], normalized_width=width)
    def linear(name, x, weight, width):
        return op(name, 'bf16_linear', [x, weight], (1, width))
    x = op('embedding', 'lookup', ['token', 'embed_tokens.weight'], (1, H))
    x = op('hidden', 'mul', [x, 'normalizer'], (1, H))
    ple = op('ple_embed', 'lookup', ['token', 'embed_tokens_per_layer.weight'], (1, L * P), invalid_token_maps_to_zero=True)
    ple = op('ple_scaled', 'mul', [ple, 'embed_scale_per_layer'], (1, L * P))
    projection = linear('ple_project', x, 'per_layer_model_projection.weight', L * P)
    projection = op('ple_project_scaled', 'mul', [projection, 'per_layer_projection_scale'], (1, L * P))
    projection = op('ple_norm', 'rmsnorm_cast_weight', [projection, 'per_layer_projection_norm.weight'], (1, L, P), epsilon=c['rms_norm_eps'], normalized_width=P)
    ple = op('ple_sum', 'add', [projection, ple], (1, L * P))
    ple = op('ple', 'mul', [ple, 'per_layer_input_scale'], (1, L, P))
    for i, kind in enumerate(c['layer_types']):
        s = f'layers.{i}'
        full = kind == 'full_attention'
        D = (c.get('global_head_dim') or c['head_dim']) if full else c['head_dim']
        NQ, NK = c['num_attention_heads'], c['num_key_value_heads']
        shared = i >= first_shared
        target = max(j for j in range(first_shared) if c['layer_types'][j] == kind) if shared else i
        residual = x
        n = norm(s+'.input_norm', x, s+'.input_layernorm.weight', H)
        qkv = linear(s+'.qkv', n, s+'.self_attn.'+('q_proj' if shared else 'qkv_proj')+'.weight', NQ*D if shared else (NQ+2*NK)*D)
        q = op(s+'.q', 'slice', [qkv], (1, NQ, D), offset=0, length=NQ*D)
        q = norm(s+'.q_norm', q, s+'.self_attn.q_norm.weight', D)
        rope = c['rope_parameters'][kind]
        # Proportional full RoPE rotates pairs across HEAD halves, with zero
        # frequencies after the first64 pairs. It is NOT contiguous first128.
        q = op(s+'.q_rope', 'gemma_rope', [q, 'position'], (1, NQ, D), head_dim=D, theta=rope['rope_theta'], proportional=rope.get('rope_type')=='proportional', rotary_fraction=rope.get('partial_rotary_factor', 1.0))
        if not shared:
            k = op(s+'.k', 'slice', [qkv], (1, NK, D), offset=NQ*D, length=NK*D)
            v = op(s+'.v', 'slice', [qkv], (1, NK, D), offset=(NQ+NK)*D, length=NK*D)
            k = norm(s+'.k_norm', k, s+'.self_attn.k_norm.weight', D)
            k = op(s+'.k_rope', 'gemma_rope', [k, 'position'], (1, NK, D), head_dim=D, theta=rope['rope_theta'], proportional=rope.get('rope_type')=='proportional', rotary_fraction=rope.get('partial_rotary_factor', 1.0))
            v = op(s+'.v_norm', 'rmsnorm_cast_weight', [v], (1, NK, D), epsilon=c['rms_norm_eps'])
            op(s+'.cache_write', 'kv_store', [k, v, 'position', f'cache.{i}'], (), owner=i)
        a = op(s+'.attention', 'gemma_attention', [q, f'cache.{target}', 'position', f'layers.{target}.cache_write'], (1, NQ*D), scale=1.0, window=0 if full else c['sliding_window'], read_only=shared, kv_owner=target)
        a = linear(s+'.o', a, s+'.self_attn.o_proj.weight', H)
        a = norm(s+'.post_attention', a, s+'.post_attention_layernorm.weight', H)
        x = op(s+'.attn_residual', 'add', [a, residual], (1, H))
        residual = x
        a = norm(s+'.pre_ff', x, s+'.pre_feedforward_layernorm.weight', H)
        I = c['intermediate_size'] * (2 if shared and c['use_double_wide_mlp'] else 1)
        a = linear(s+'.gate_up', a, s+'.mlp.gate_up_proj.weight', 2*I)
        a = op(s+'.activation', 'gelu_tanh_mul', [a], (1, I), fused_float_intermediate=True)
        a = linear(s+'.down', a, s+'.mlp.down_proj.weight', H)
        a = norm(s+'.post_ff', a, s+'.post_feedforward_layernorm.weight', H)
        x = op(s+'.ff_residual', 'add', [a, residual], (1, H))
        a = linear(s+'.ple_gate', x, s+'.per_layer_input_gate.weight', P)
        a = op(s+'.ple_gelu', 'gelu_tanh', [a], (1, P))
        pi = op(s+'.ple_input', 'slice', [ple], (1, P), offset=i*P, length=P)
        a = op(s+'.ple_gated', 'mul', [a, pi], (1, P))
        a = linear(s+'.ple_project', a, s+'.per_layer_projection.weight', H)
        a = norm(s+'.ple_post', a, s+'.post_per_layer_input_norm.weight', H)
        x = op(s+'.ple_residual', 'add', [x, a], (1, H))
        x = op(s+'.scaled', 'mul', [x, s+'.layer_scalar'], (1, H))
    x = norm('final_norm', x, 'norm.weight', H)
    x = linear('logits', x, 'embed_tokens.weight', c['vocab_size'])
    # Preserve three represented BF16 operations of the actual LogitsProcessor.
    x = op('logits_div', 'div_scalar', [x], (1, c['vocab_size']), value=c['final_logit_softcapping'])
    x = op('logits_tanh', 'tanh', [x], (1, c['vocab_size']))
    op('logits_softcap', 'mul_scalar', [x], (1, c['vocab_size']), value=c['final_logit_softcapping'])
    return g


@dataclass
class DecodeProgress:
    """Host contract for greedy natural stopping; not a device decoding loop."""
    prompt_tokens: int
    max_tokens: int
    eos_ids: tuple = (1, 106)
    generated: tuple = ()

    def __post_init__(self):
        if self.prompt_tokens < 1 or self.max_tokens < 1 or self.prompt_tokens + self.max_tokens > 32768:
            raise ValueError('combined context budget exceeded')

    @property
    def next_position(self):
        return self.prompt_tokens + len(self.generated) - 1

    def accept(self, token):
        if self.finished:
            raise RuntimeError('cannot advance a finished sequence')
        self.generated += (int(token),)

    @property
    def finished(self):
        return len(self.generated) >= self.max_tokens or bool(self.generated and self.generated[-1] in self.eos_ids)


if __name__ == '__main__':
    import argparse
    from dataclasses import asdict
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads((args.root/'models/gemma-4-E2B-it/config.json').read_text())
    out={'scope':'unlowered single-token E2B graph; not GPU or persistent decoding evidence',
         'source_sha256':bind_sources(args.root),
         'tasks':[asdict(t) for t in graph(config).tasks]}
    args.output.write_text(json.dumps(out,indent=2)+'\n')
