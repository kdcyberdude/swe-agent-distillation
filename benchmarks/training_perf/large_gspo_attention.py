"""Opt-in SFT fused attention for variable-length, unpadded QAT GSPO learners.

The generation SDPA route is independent. Qualification uses represented BF16
operands and FP64 forward/QKV VJPs before loading the full model.
"""
from contextlib import contextmanager
import os
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_attention as provider
except ImportError:
    import large_sft_attention as provider


@contextmanager
def strict(torch):
    incoming = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(incoming, warn_only=warn)


def native_control(torch):
    import gemma_tiled_efficient_training_v4 as kernel
    import gemma_tiled_efficient_training_v8 as backend
    from qat_train_attention import aligned_attend

    def compute(inputs, window, incoming=None):
        original = kernel._attend
        kernel._attend = lambda *args: aligned_attend(torch, *args)
        try:
            with torch.enable_grad():
                values = [x.detach().requires_grad_() for x in inputs]
                module = SimpleNamespace(is_causal=True, sliding_window=window,
                    num_key_value_groups=32 // values[1].shape[1])
                output, _ = backend.tiled_attention_forward(module, *values,
                    backend.TrainingMask(values[0].shape[2], window), scaling=1., is_causal=True)
                return (output.detach() if incoming is None else
                        torch.autograd.grad(output, values, incoming))
        finally:
            kernel._attend = original
    return SimpleNamespace(forward=lambda q, k, v, window: compute((q, k, v), window),
        vjp=lambda q, k, v, incoming, window: compute((q, k, v), window, incoming))


def compare(torch, core, inputs, incoming, window, control=None):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    length, dim = inputs[0].shape[2:]
    heads = inputs[1].shape[1]
    reference_inputs = [x.detach().double().requires_grad_() for x in inputs]
    positions = torch.arange(length, device=inputs[0].device)
    allowed = positions[None, :] <= positions[:, None]
    if window:
        allowed &= positions[None, :] > positions[:, None] - window
    with torch.enable_grad(), sdpa_kernel([SDPBackend.MATH]):
        reference = torch.nn.functional.scaled_dot_product_attention(reference_inputs[0],
            reference_inputs[1].repeat_interleave(32 // heads, 1),
            reference_inputs[2].repeat_interleave(32 // heads, 1),
            attn_mask=allowed, scale=1.).transpose(1, 2)
        gradients = torch.autograd.grad(reference, reference_inputs, incoming.double())
    with strict(torch):
        output = core.forward(*inputs, window)
        actual_gradients = core.vjp(*inputs, incoming, window)
    actuals = dict(candidate=(output, *actual_gradients))
    if control is not None:
        actuals['native'] = (control.forward(*inputs, window), *control.vjp(*inputs, incoming, window))
    comparisons = {}
    for name, values in actuals.items():
        comparisons[name] = []
        for actual, expected in zip(values, (reference, *gradients), strict=True):
            error = (actual.double() - expected.detach()).abs()
            relative = float(error.norm() / expected.detach().norm().clamp_min(1e-30))
            rms = expected.detach().square().mean().sqrt()
            edges = torch.tensor([.001, .002, .005, .01, .02, .05, .1], device=error.device)
            counts = torch.bincount(torch.bucketize((error / rms.clamp_min(1e-30)).flatten(), edges),
                minlength=len(edges) + 1).cpu().tolist()
            comparisons[name].append(dict(relative_l2=relative, max_absolute=float(error.max()),
                reference_rms=float(rms), absolute_error_over_reference_rms=dict(
                    upper_edges=edges.cpu().tolist(), counts=counts),
                finite=bool(torch.isfinite(actual).all()), passed=relative <= .02))
    return dict(dim=dim, kv_heads=heads, query_heads=32, length=length, window=window,
        incoming_nonzero=bool(incoming.ne(0).any()), relative_l2_limit=.02, forward_QKV=comparisons,
        passed=all(x['passed'] and x['finite'] for rows in comparisons.values() for x in rows))


def qualify(torch, core, device, control=None):
    """Predeclared 2% relative-L2 gates, including irregular response tails."""
    rows = []
    for dim, heads, window in [(512, 4, None), (256, 16, 1024)]:
        for length in (129, 257, 1037):
            inputs = [torch.randn(1, h, length, dim, device=device,
                dtype=torch.bfloat16) / dim**.25 for h in (32, heads, heads)]
            incoming = torch.randn(1, length, 32, dim, device=device, dtype=torch.bfloat16)
            row = compare(torch, core, inputs, incoming, window, control)
            rows.append(row)
            if not row['passed']:
                output = Path(os.environ['RL_BASELINE_OUTPUT_ROOT']) / 'run' / ('rank' + os.environ['RANK'])
                torch.save(dict(inputs=[x.cpu() for x in inputs], incoming=incoming.cpu(), result=row),
                    output / 'synthetic-attention-failure.pt')
                raise ValueError('GSPO fused attention FP64 gate failed: ' + str(row))
    return rows


def actual_prefix(inputs, incoming):
    gradient = incoming[:, :129].detach()
    if not bool(gradient.ne(0).any()):
        return None
    return [x[:, :, :129].detach().contiguous() for x in inputs], gradient.contiguous()


def install(torch, audit, name='sft_fused'):
    import gemma_tiled_efficient_training_v8 as native
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    original = ALL_ATTENTION_FUNCTIONS[native.NAME]
    selected = provider
    if name == 'native_pack':
        import large_gspo_native_pack
        selected = large_gspo_native_pack
    elif name != 'sft_fused':
        raise ValueError('Known explicit GSPO attention candidate required')
    core = selected.create(torch, enabled=True)
    audit['gspo_attention_provider'] = name
    control = native_control(torch)
    audit['gspo_attention_FP64_gates'] = qualify(torch, core, 'cuda', control)
    audit['gspo_attention_calls'] = dict(forward=0, backward=0)
    audit['gspo_actual_input_gates'] = {}
    timings = []

    def measured(phase, window, callback):
        # Bounded CUDA events measure the actual attention kernels. CPU saved
        # tensor transfers and FSDP costs remain in the whole-learner ledger.
        if len(timings) >= 240:
            return callback()
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        with torch.profiler.record_function('GSPO_attention_' + phase):
            output = callback()
        end.record()
        timings.append((phase, window, begin, end))
        return output

    class Attention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, window):
            ctx.save_for_backward(q, k, v)
            ctx.window = window
            with strict(torch):
                output = measured('forward', window, lambda: core.forward(q, k, v, window))
            audit['gspo_attention_calls']['forward'] += 1
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            q, k, v = ctx.saved_tensors
            key = 'global' if ctx.window is None else 'local'
            probe = actual_prefix((q, k, v), incoming) if key not in audit['gspo_actual_input_gates'] else None
            if probe is not None:
                # A short prefix preserves represented actual operands and
                # incoming gradients while bounding FP64 reference memory.
                inputs, gradient = probe
                row = compare(torch, core, inputs, gradient, ctx.window, control)
                audit['gspo_actual_input_gates'][key] = row
                output = Path(os.environ['RL_BASELINE_OUTPUT_ROOT']) / 'run' / ('rank' + os.environ['RANK'])
                torch.save(dict(inputs=[x.cpu() for x in inputs], incoming=gradient.cpu(), result=row),
                    output / ('actual-attention-' + key + '.pt'))
                if not row['passed']:
                    raise ValueError('Actual-input GSPO attention FP64 gate failed: ' + str(row))
            with strict(torch):
                gradients = measured('backward', ctx.window, lambda: core.vjp(q, k, v, incoming, ctx.window))
            audit['gspo_attention_calls']['backward'] += 1
            return (*gradients, None)

    def forward(module, q, k, v, mask, dropout=0., scaling=None,
                is_causal=None, position_bias=None, **kwargs):
        window = module.sliding_window
        if (dropout != 0 or scaling != 1. or is_causal is False or not module.is_causal
                or position_bias is not None or kwargs.get('output_attentions', False)
                or not isinstance(mask, native.TrainingMask)
                or mask.length != q.shape[2] or mask.window != window):
            raise ValueError('Unpadded complete-response causal/local TrainingMask required')
        return Attention.apply(q, k, v, window), None

    ALL_ATTENTION_FUNCTIONS.register(native.NAME, forward)

    def restore():
        if ALL_ATTENTION_FUNCTIONS[native.NAME] is not forward:
            raise ValueError('GSPO learner attention ownership changed')
        ALL_ATTENTION_FUNCTIONS.register(native.NAME, original)
        torch.cuda.synchronize()
        audit['gspo_attention_profile'] = [dict(phase=phase, window=window,
            cuda_milliseconds=begin.elapsed_time(end)) for phase, window, begin, end in timings]
    return restore
