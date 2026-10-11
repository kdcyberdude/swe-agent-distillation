"""CPU-only source inverses, geometry and actual binding-lifetime regressions."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import ModuleType, SimpleNamespace as NS

resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
os.sched_setaffinity(0, {43})
began = time.monotonic()
HERE = Path(__file__).resolve().parent
PREFIX = 'grpo-fullcycle-small-default-20261011-'
path = HERE / (PREFIX + 'tiled-binding-v1.py')
spec = importlib.util.spec_from_file_location('_small_grpo_binding_cpu', path)
binding = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = binding
spec.loader.exec_module(binding)

pins = {}
for name, seams in (('e2b_grpo_native_v2.py', binding.factory_seams()),
                    ('e2b_grpo_native_v5.py', binding.helper_seams()),
                    ('e2b_offpolicy_cycle_core_v2.py', binding.cycle_seams())):
    original = binding.source(name)
    fork = binding.checked_render(original, seams)
    assert binding.transform(fork, seams, inverse=True) == original
    assert len(seams) == {'e2b_grpo_native_v2.py': 1, 'e2b_grpo_native_v5.py': 3,
                          'e2b_offpolicy_cycle_core_v2.py': 2}[name]
    pins[str(HERE / name)] = binding.PINS[name]
    pins[str(HERE / name) + ':rendered'] = hashlib.sha256(fork.encode()).hexdigest()
candidate = binding.load_candidate()
oldcore, oldpoint = candidate.sources(candidate.provider())
coretext, pointtext = binding.tiled_sources(candidate)
assert binding.transform(coretext, [('q.shape[2] != 32768', 'not 2 <= q.shape[2] <= 32768'),
    ('Exact E2B B1/Q8/T32768 operation only', 'Small GRPO B1/Q8/T2..32768 operation only')], inverse=True) == oldcore
assert binding.transform(pointtext, [('total != 32768', 'not 2 <= total <= 32768')], inverse=True) == oldpoint
ast.parse(pointtext)
scope = {}
exec(compile(coretext, 'cpu_only_tiled_geometry', 'exec'), scope)
flags = NS(allow_tf32=False, allow_bf16_reduced_precision_reduction=False,
           allow_fp16_reduced_precision_reduction=False)
fake = NS(bfloat16='BF16', are_deterministic_algorithms_enabled=lambda: True,
    is_deterministic_algorithms_warn_only_enabled=lambda: False,
    backends=NS(cuda=NS(matmul=flags)))
geometry = scope['create'](fake, enabled=True)
device = NS(type='cuda')


def tensor(shape, dtype='BF16'):
    return NS(shape=shape, ndim=len(shape), dtype=dtype, device=device)


def rejects(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError('Negative accepted')


geometries = []
for tokens in (2, 255, 256, 257, 511, 512, 513, 1024, 1025, 8192, 15988, 32768):
    for dim, window in ((256, 512), (512, None)):
        q, k, v = tensor((1, 8, tokens, dim)), tensor((1, 1, tokens, dim)), tensor((1, 1, tokens, dim))
        assert geometry.validate(q, k, v, tensor((1, tokens, 8, dim)), window) == (tokens, dim, 8)
        rows = scope['blocks'](tokens, window)
        assert rows[0][0] == 0 and rows[-1][1] == tokens
        assert sum(end - start for start, end, _ in rows) == tokens
        assert rows[::-1] == scope['blocks'](tokens, window, reverse=True)
        for index, (start, end, key_start) in enumerate(rows):
            if index:
                assert rows[index - 1][1] == start
            assert key_start == (max(0, start - window + 1) if window else 0)
            for query in {start, end - 1}:
                for key in {0, key_start, query, min(tokens - 1, query + 1), max(0, query - (window or tokens))}:
                    assert scope['allowed'](query, key, tokens, window) == (0 <= key <= query and (window is None or query - key < window))
        geometries.append({'tokens': tokens, 'dim': dim, 'window': window, 'blocks': len(rows),
            'max_FP32_tile_bytes': max(8 * (end - start) * (end - key_start) * 4 for start, end, key_start in rows)})
for tokens in (0, 1, 32769):
    rejects(lambda tokens=tokens: geometry.validate(tensor((1, 8, tokens, 512)),
        tensor((1, 1, tokens, 512)), tensor((1, 1, tokens, 512)), window=None))
    rejects(lambda tokens=tokens: binding.mask_mapping(tensor((1, tokens), 'torch.int64')))
rejects(lambda: binding.mask_mapping(tensor((2, 8192), 'torch.int64')))
rejects(lambda: binding.mask_mapping(tensor((1, 8192), 'torch.int32')))
rejects(lambda: binding.create(None))


class Function:
    @classmethod
    def apply(cls, *args):
        ctx = NS()
        ctx.save_for_backward = lambda *values: setattr(ctx, 'saved_tensors', values)
        cls.latest = ctx
        Function.latest_class = cls
        return cls.forward(ctx, *args)


fake.autograd = NS(Function=Function)
events = []


def forward(q, k, v, window):
    geometry.validate(q, k, v, window=window)
    events.append('forward')
    return tensor((1, q.shape[2], 8, q.shape[-1]))


def vjp(q, k, v, incoming, window):
    geometry.validate(q, k, v, incoming, window)
    events.append('backward')
    return q, k, v


provider = binding.attention_provider(fake, NS(validate=geometry.validate, forward=forward, vjp=vjp))
gemma = ModuleType('transformers.models.gemma4.modeling_gemma4')
gemma.eager_attention_forward = previous = object()
package = ModuleType('transformers.models.gemma4')
package.modeling_gemma4 = gemma
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
sys.modules[package.__name__] = package
sys.modules[gemma.__name__] = gemma
for dim, window in ((256, 512), (512, None)):
    module = NS(num_key_value_groups=8, sliding_window=window, layer_idx=0 if window else 4)
    q, k, v = tensor((1, 8, 32768, dim)), tensor((1, 1, 32768, dim)), tensor((1, 1, 32768, dim))
    mask = binding.mask_mapping(tensor((1, 32768), 'torch.int64'))['sliding_attention' if window else 'full_attention']
    rejects(lambda: provider.attention_forward(module, q, k, v, mask, scaling=1., sliding_window=window))
    with provider.installed_attention() as calls:
        output, probabilities = provider.attention_forward(module, q, k, v, mask, scaling=1., sliding_window=window)
        assert output.shape == (1, 32768, 8, dim) and probabilities is None
        actual = Function.latest_class
        assert actual.backward(actual.latest, output) == (q, k, v, None)
        assert len(calls) == 1 and calls[0]['full_TT_mask_allocated'] is False
        rejects(lambda: provider.attention_forward(module, q, k, v, None, scaling=1., sliding_window=window))
        rejects(lambda: provider.attention_forward(module, q, k, v, binding.CausalMask(32767, window), scaling=1., sliding_window=window))
        rejects(lambda: provider.attention_forward(module, q, k, v, mask, scaling=.5, sliding_window=window))
        rejects(lambda: provider.attention_forward(module, q, k, v, mask, dropout=.1, scaling=1., sliding_window=window))
        rejects(lambda: provider.attention_forward(module, q, k, v, mask, scaling=1., sliding_window=window, output_attentions=True))
        rejects(lambda: provider.installed_attention().__enter__())
    assert gemma.eager_attention_forward is previous and provider._active_calls is None
    rejects(lambda: actual.backward(actual.latest, output))
try:
    with provider.installed_attention():
        raise RuntimeError('injected failure')
except RuntimeError:
    pass
assert gemma.eager_attention_forward is previous and provider._active_calls is None
assert events == ['forward', 'backward', 'forward', 'backward']
del sys.modules[package.__name__], sys.modules[gemma.__name__]

model_source = HERE.parents[1] / '.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
raw = model_source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == binding.GEMMA_SOURCE_SHA
text = raw.decode()
assert 'if not isinstance(causal_mask_mapping := attention_mask, dict):' in text
assert 'attention_mask=causal_mask_mapping[self.config.layer_types[i]]' in text
assert 'shared_kv_states[self.layer_type] = key_states, value_states' in text
assert 'position_ids = position_ids.unsqueeze(0)' in text
assert not any(name == 'torch' or name.startswith('torch.') for name in sys.modules)
pins[str(model_source)] = binding.GEMMA_SOURCE_SHA
pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
pins[str(candidate.PROVIDER)] = candidate.PIN
pins.update({str(HERE / name): pin for name, pin in candidate.provider().SOURCES.values()})
report = {'schema': 'small_GRPO_tiled_native_learner_source_proof_v1', 'passed': True,
    'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
    'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    'whole_source_inverses': ['native_factory', 'native_v5', 'prospective_cycle_v2', 'tiled_core', 'pointwise'],
    'actual_attention_forward_backward_lifetime_and_cleanup_executed_with_strict_stubs': True,
    'arithmetic_mode': binding.ARITHMETIC, 'geometry': geometries, 'source_sha256': pins,
    'GPU_calls': 0, 'framework_imports': 0, 'model_header_tensor_DSO_payload_reads': 0,
    'source_inverse_preserves': ['action_masks', 'global_token_targets', 'positions', 'native_FP32_selected_head',
        'actual_behavior_q', 'KL0', 'clip_epsilon0.2', 'population_advantages', 'interval_denominators',
        'zero_variance_no_update', 'original_one_group_one_Adam_step', 'AdamW_lr1e-5', 'grad_clip1'],
    'native_model_runtime_executed': False, 'numerical_qualified': False,
    'full_model32K_fit_qualified': False, 'full_cycle_admitted': False, 'direct_P2P_reload_implemented': False}
with (HERE / (PREFIX + 'source-proof-v1.json')).open('x') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
print(json.dumps({key: value for key, value in report.items() if key not in ('source_sha256', 'geometry')}))
