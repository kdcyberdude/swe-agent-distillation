"""Operation screen: accumulate all query heads into shared FP32 K/V gradients.

The represented BF16 primal, score packing, and dQ products stay unchanged.
K/V gradients omit the native per-head BF16 cast, so this is a reduction-order
candidate requiring the original numerical and training-quality gates.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = {0: None, 1: 2048, 2: 3072, 3: 4096}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vjp(torch, score, delta_kernel, incoming, query, key, value, output, lse,
        *, chunk, columns, warps):
    if incoming.stride(-1) != 1:
        incoming = incoming.contiguous()
    length = query.shape[1]
    heads, dim = query.shape[2:]
    delta = torch.empty((heads, length), device=query.device, dtype=torch.float32)
    delta_kernel[((length + 15) // 16, heads)](
        output, incoming, delta, length, *output.stride()[1:3],
        *incoming.stride()[1:3], 16, num_warps=4, enable_fp_fusion=False)
    q, k, g = [t.transpose(1, 2).squeeze(0) for t in (query, key, incoming)]
    dq = torch.empty_like(q, memory_format=torch.contiguous_format)
    dk = torch.zeros((1, length, dim), device=query.device, dtype=torch.float32)
    dv = torch.zeros_like(dk)
    scratch = torch.empty((2, heads, chunk, length), device=query.device, dtype=torch.bfloat16)
    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        rows = end - start
        count = heads * rows * end
        p = scratch[0].view(-1)[:count].view(heads, rows, end)
        ds = scratch[1].view(-1)[:count].view(heads, rows, end)
        score.kernel()[((rows + 63) // 64, (end + columns - 1) // columns, heads)](
            query, key, value, incoming, lse, delta, p, ds, length, rows, end, start,
            *query.stride()[1:3], *key.stride()[1:3], *value.stride()[1:3],
            *incoming.stride()[1:3], lse.stride(1), 64, columns, 32,
            num_warps=warps, num_stages=2, enable_fp_fusion=False)
        dq[:, start:end].copy_(torch.bmm(ds, k[:, :end]))
        # Packed scores already flatten without a copy. Only the small Q/G
        # operand is packed, rather than transposing a quadratic score buffer.
        qs = q[:, start:end].reshape(1, heads * rows, dim)
        score._accumulate(torch, dk[:, :end], ds.view(1, heads * rows, end), qs)
        gs = g[:, start:end].reshape(1, heads * rows, dim)
        score._accumulate(torch, dv[:, :end], p.view(1, heads * rows, end), gs)
    return dq.unsqueeze(0), dk.to(torch.bfloat16).unsqueeze(0), dv.to(torch.bfloat16).unsqueeze(0)


def create(torch, *, enabled=False, tile=0):
    if enabled is not True or tile not in CONFIGS:
        raise ValueError('Explicit shared-KV attention screen required')
    if tile == 0:
        return load(HERE / 'small_sft_attention_schedule.py', 'shared_kv_control').create(torch, enabled=True)
    score = load(HERE / 'small_sft_score_attention.py', 'shared_kv_score')
    base = load(HERE / 'small_sft_bmm_attention.py', 'shared_kv_delta')
    stream = load(HERE / 'research/small_sft50_bf16_stream_forward.py', 'shared_kv_stream')
    columns, warps = (64, 4) if torch.cuda.get_device_capability()[0] == 8 else (128, 8)

    class Shared(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value):
            q = query.transpose(1, 2)
            k, v = [t.transpose(1, 2).expand(-1, -1, 8, -1) for t in (key, value)]
            output, lse = stream.forward(torch, q, k, v, tile=64, columns=64, warps=8)
            ctx.save_for_backward(q, k, v, output, lse)
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            gradients = vjp(torch, score, base.kernels()[0], incoming, *ctx.saved_tensors,
                            chunk=CONFIGS[tile], columns=columns, warps=warps)
            return tuple(g if needed else None for g, needed in zip(gradients, ctx.needs_input_grad))

    def attention(query, key, value):
        if (tuple(query.shape[:2]) != (1, 8) or tuple(key.shape[:2]) != (1, 1)
                or query.shape[2:] != key.shape[2:] or key.shape != value.shape
                or query.shape[-1] != 512 or not 0 < query.shape[2] <= 32768
                or any(t.dtype != torch.bfloat16 or not t.is_cuda or t.device != query.device
                       or t.stride(-1) != 1 for t in (query, key, value))):
            raise ValueError('Fixed E2B BF16 global8:1 D512 contract required')
        return Shared.apply(query, key, value)
    return attention
