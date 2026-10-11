"""Default-off small GRPO learner binding; source preparation, no admission.

The original selected-score, clipped objective, adapter topology and Adam paths
are retained. Tiled attention has a new arithmetic identity and is unqualified.
No framework is imported until an admitted caller explicitly calls create().
"""
import ast
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ARITHMETIC = 'default_BF16_body_centeredBF16_tiled_attention_FP32_head_stable_selected_VJP_v3'
PINS = {
    'e2b-sft-32k-context-resume-20261011-attention-candidate-v1.py': '2fff9f0f63089bcb28a40ace894f55d1e568450112f2c2f65dd84c7a220b9ad9',
    'e2b_grpo_native_v2.py': '3dfd6c03cf39e6a32bd4d73861931dc1c2e85e2333c6f48381d99395a81f6cb3',
    'e2b_grpo_native_v5.py': '74abdb108055e474532abe30f0334597e7f923f1ba3f5822d13b61cc74ecf828',
    'e2b_offpolicy_cycle_core_v2.py': 'b223e89094ad864bd1b144fd5cc8e0d81dccd11dd0b95303fcf844ed00a08149',
}
GEMMA_SOURCE_SHA = '299f43aa238020eee25c1c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7'


def source(name):
    raw = (HERE / name).read_bytes()
    if len(raw) > 2**20 or hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError('Frozen learner binding source changed: ' + name)
    return raw.decode()


def transform(code, seams, inverse=False):
    for before, after in reversed(seams) if inverse else seams:
        old, new = (after, before) if inverse else (before, after)
        if code.count(old) != 1:
            raise ValueError('Exactly one private learner source seam required: ' + old)
        code = code.replace(old, new, 1)
    return code


def checked_render(code, seams):
    rendered = transform(code, seams)
    if transform(rendered, seams, inverse=True) != code:
        raise ValueError('Whole learner source inverse failed')
    ast.parse(rendered)
    return rendered


def factory_seams():
    return [("return self.text_model(input_ids=ids, use_cache=False).last_hidden_state",
             "return self.text_model(input_ids=ids, attention_mask=_mask_mapping(ids), use_cache=False).last_hidden_state")]


def helper_seams():
    return [('import e2b_attention_candidate_v2_integration as _attention',
             '_attention = _ATTENTION_PROVIDER'),
            ("ARITHMETIC = 'default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'",
             'ARITHMETIC = ' + repr(ARITHMETIC)),
            ('make_policy = _native.make_policy', 'make_policy = _TILED_FACTORY.make_policy')]


def cycle_seams():
    return [("ARITHMETIC='default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'",
             'ARITHMETIC=' + repr(ARITHMETIC)),
            ("helper=value.module('benchmarks/training_perf/research/e2b_grpo_native_v5.py','_e2b_offpolicy_native_v5')",
             'helper=_TILED_NATIVE')]


def tiled_sources(candidate):
    core, pointwise = candidate.sources(candidate.provider())
    core = checked_render(core, [('q.shape[2] != 32768', 'not 2 <= q.shape[2] <= 32768'),
                                ('Exact E2B B1/Q8/T32768 operation only', 'Small GRPO B1/Q8/T2..32768 operation only')])
    pointwise = checked_render(pointwise, [('total != 32768', 'not 2 <= total <= 32768')])
    return core, pointwise


def load_candidate():
    path = HERE / 'e2b-sft-32k-context-resume-20261011-attention-candidate-v1.py'
    source(path.name)
    spec = importlib.util.spec_from_file_location('_small_grpo_tiled_source_provider', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class CausalMask:
    tokens: int
    window: int | None


def mask_mapping(ids):
    # One native single-document segment: no padding, packing or custom positions.
    if (ids.ndim != 2 or ids.shape[0] != 1 or not 2 <= ids.shape[1] <= 32768
            or ids.device.type != 'cuda' or str(ids.dtype) != 'torch.int64'):
        raise ValueError('One unpadded CUDA long segment of2..32768 tokens required')
    return {name: CausalMask(ids.shape[1], window)
            for name, window in (('full_attention', None), ('sliding_attention', 512))}


def attention_provider(torch, core):
    attention = ModuleType('_small_grpo_tiled_attention')
    attention._active_calls = None

    def require_context():
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        if (attention._active_calls is None or gemma.eager_attention_forward is not attention.attention_forward
                or torch.backends.cuda.matmul.allow_tf32):
            raise ValueError('Tiled learner context must span forward/backward/checkpoint replay')

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, window):
            require_context()
            ctx.save_for_backward(q, k, v)
            ctx.window = window
            return core.forward(q, k, v, window)

        @staticmethod
        def backward(ctx, incoming):
            require_context()
            q, k, v = ctx.saved_tensors
            gradients = core.vjp(q, k, v, incoming, ctx.window)
            return (*gradients, None)

    def attention_forward(module, query, key, value, attention_mask, dropout=0.,
                          scaling=None, softcap=None, **kwargs):
        require_context()
        window = kwargs.get('sliding_window')
        if (not isinstance(attention_mask, CausalMask) or attention_mask.tokens != query.shape[2]
                or attention_mask.window != window or dropout != 0 or scaling != 1.
                or softcap is not None or kwargs.get('output_attentions', False)
                or module.num_key_value_groups != 8 or window != module.sliding_window
                or (query.shape[-1], window) not in ((256, 512), (512, None))):
            raise ValueError('Native E2B causal/local mask, scale1, GQA8 and no dropout/attention export required')
        core.validate(query, key, value, window=window)
        attention._active_calls.append({'layer_idx': module.layer_idx,
            'Q_shape': list(query.shape), 'K_shape': list(key.shape), 'V_shape': list(value.shape),
            'window': window, 'mask_kind': 'single_document_native_causal_window',
            'full_TT_mask_allocated': False, 'arithmetic_mode': ARITHMETIC})
        return Attention.apply(query, key, value, window), None

    attention.attention_forward = attention_forward

    @contextmanager
    def installed_attention():
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        if attention._active_calls is not None:
            raise ValueError('Nested tiled learner contexts are not admitted')
        previous = gemma.eager_attention_forward
        calls = []
        try:
            attention._active_calls = calls
            gemma.eager_attention_forward = attention_forward
            yield calls
            require_context()
        finally:
            gemma.eager_attention_forward = previous
            attention._active_calls = None

    attention.installed_attention = installed_attention
    return attention


def create(torch, *, enabled=False):
    if not enabled:
        raise RuntimeError('Root must explicitly enable this unqualified learner preparation')
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    raw = Path(gemma.__file__).read_bytes()
    if len(raw) > 2**20 or hashlib.sha256(raw).hexdigest() != GEMMA_SOURCE_SHA:
        raise ValueError('Actual native Gemma dictionary-mask/attention/KV-sharing source changed')
    candidate = load_candidate()
    original = candidate.provider()
    core_source, pointwise_source = tiled_sources(candidate)
    geometry = {}
    exec(compile(pointwise_source, __file__ + ':pointwise', 'exec'), geometry)
    core_module = ModuleType('_small_grpo_variable_t_core')
    core_module.__dict__['_fused_pack'] = geometry['_pointwise'](torch, original._bind_kernel())
    exec(compile(core_source, __file__ + ':core', 'exec'), core_module.__dict__)
    core = original._load('fill').create(torch, core_module.create(torch, enabled=True), enabled=True)
    attention = attention_provider(torch, core)
    factory = ModuleType('_small_grpo_tiled_factory')
    factory.__dict__.update(__file__=str(HERE / 'e2b_grpo_native_v2.py'), _mask_mapping=mask_mapping)
    exec(compile(checked_render(source('e2b_grpo_native_v2.py'), factory_seams()),
                 __file__ + ':factory', 'exec'), factory.__dict__)
    helper = ModuleType('_small_grpo_tiled_native')
    helper.__dict__.update(_ATTENTION_PROVIDER=attention, _TILED_FACTORY=factory)
    exec(compile(checked_render(source('e2b_grpo_native_v5.py'), helper_seams()),
                 __file__ + ':native', 'exec'), helper.__dict__)
    cycle = ModuleType('_small_grpo_tiled_cycle')
    cycle.__dict__.update(__file__=str(HERE / 'e2b_offpolicy_cycle_core_v2.py'), _TILED_NATIVE=helper)
    exec(compile(checked_render(source('e2b_offpolicy_cycle_core_v2.py'), cycle_seams()),
                 __file__ + ':cycle', 'exec'), cycle.__dict__)
    return SimpleNamespace(native=helper, cycle=cycle, attention=attention, operation=core,
        arithmetic_mode=ARITHMETIC, admitted=False, numerical_qualified=False)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"full_cycle_admitted":false}')
