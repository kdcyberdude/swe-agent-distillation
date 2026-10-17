"""Same represented BF16 notebook SFT operands/upstream against a tiled FP32 VJP."""
import argparse
import json
from pathlib import Path
import sys

from protocol import sha, write

POLICY = dict(forward_relative_l2=.01, gradient_relative_l2=.02,
              forward_peak_normalized_error=.10, gradient_peak_normalized_error=.20)


def reference(torch, query, key, value, incoming, window, dtype=None):
    dtype = dtype or torch.float32
    q, k, v = (tensor.to(dtype) for tensor in (query, key, value))
    g = incoming.transpose(1, 2).to(dtype)
    y, dq, dk, dv = torch.empty_like(q), torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)
    length = q.shape[2]
    for start in range(0, length, 128):
        end = min(start+128, length)
        low = max(0, start-window+1)
        qi, ki = torch.arange(start, end, device=q.device), torch.arange(low, end, device=q.device)
        allowed = (ki[None, :] <= qi[:, None]) & (ki[None, :] > qi[:, None]-window)
        qs, ks, vs, gs = q[:, :, start:end], k[:, :, low:end], v[:, :, low:end], g[:, :, start:end]
        p = (qs @ ks.transpose(-1, -2)).masked_fill(~allowed, -float('inf')).softmax(-1)
        dp = gs @ vs.transpose(-1, -2)
        ds = p * (dp-(p*dp).sum(-1, keepdim=True))
        y[:, :, start:end], dq[:, :, start:end] = p @ vs, ds @ ks
        dk[:, :, low:end] += (ds.transpose(-1, -2) @ qs).sum(1, keepdim=True)
        dv[:, :, low:end] += (p.transpose(-1, -2) @ gs).sum(1, keepdim=True)
    return dict(Y=y.transpose(1, 2), dQ=dq, dK=dk, dV=dv)


def metrics(torch, actual, expected, name):
    error = actual.float()-expected.float()
    relative = float(error.double().norm()/expected.double().norm().clamp(min=1e-30))
    peak = float(expected.abs().max())
    maximum = float(error.abs().max()) / max(peak, 1e-30)
    forward = name == 'Y'
    sample = error.abs().flatten()[::max(1, error.numel()//65536)].float()
    return dict(relative_l2=relative, peak_normalized_error=maximum,
        absolute_error_percentiles=torch.quantile(sample, torch.tensor([.5, .9, .99], device=sample.device)).tolist(),
        passed=bool(torch.isfinite(actual).all()) and relative <= POLICY['forward_relative_l2' if forward else 'gradient_relative_l2']
            and maximum <= POLICY['forward_peak_normalized_error' if forward else 'gradient_peak_normalized_error'])


def run(capture, output):
    import torch
    from safetensors.torch import load_file
    sys.path.append('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
    import small_sft_bmm_attention
    import small_sft_global_attention
    import small_sft_flash_attention
    result = dict(policy=POLICY, passed=True, actual_inputs=True, cases={}, captures_valid=True,
        native_controls_within_policy=True, acceptance='Candidate must meet the unchanged precision policy; native controls are diagnostic')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for kind, dim in (('global', 512), ('local', 256)):
        metadata = json.loads((capture / (kind+'-attention.json')).read_text())
        path = capture / (kind+'-attention.safetensors')
        if sha(path) != metadata['sha256']:
            raise ValueError('Actual SFT capture changed')
        tensors = load_file(str(path))
        q, k, v, incoming = [tensors[name].cuda() for name in ('query', 'key', 'value', 'incoming')]
        if q.shape[-1] != dim or q.dtype != torch.bfloat16 or incoming.dtype != torch.bfloat16:
            raise ValueError('Actual represented BF16 geometry required')
        length = q.shape[2]
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        with torch.no_grad():
            ideal = reference(torch, q, k, v, incoming, length if kind == 'global' else 512)
        for key in ('allow_tf32', 'allow_bf16_reduced_precision_reduction', 'allow_fp16_reduced_precision_reduction'):
            setattr(torch.backends.cuda.matmul, key, metadata[key])
        if kind == 'global':
            native = small_sft_global_attention.create(torch, enabled=True)
            selected = small_sft_bmm_attention.create(torch, enabled=True)
        else:
            ids = torch.arange(length, device=q.device)
            mask = ((ids[:, None] >= ids[None, :]) & (ids[:, None]-ids[None, :] < 512))[None, None]
            native = lambda a, b, c: torch.nn.functional.scaled_dot_product_attention(
                a, b.repeat_interleave(8, dim=1), c.repeat_interleave(8, dim=1), attn_mask=mask, scale=1.).transpose(1, 2)
            selected = small_sft_flash_attention.create(torch, mask=mask, enabled=True)
        comparisons = {}
        for label, operation in (('native', native), ('candidate', selected)):
            inputs = [tensor.detach().requires_grad_() for tensor in (q, k, v)]
            y = operation(*inputs)
            gradients = torch.autograd.grad(y, inputs, incoming)
            values = dict(zip(('Y', 'dQ', 'dK', 'dV'), (y, *gradients)))
            comparisons[label] = {name: metrics(torch, values[name], ideal[name], name) for name in ideal}
            passed = all(value['passed'] for value in comparisons[label].values())
            result['passed' if label == 'candidate' else 'native_controls_within_policy'] &= passed
            del y, gradients, values, inputs
        result['cases'][kind] = dict(capture_sha256=metadata['sha256'], metadata=metadata, comparisons=comparisons)
        del ideal, q, k, v, incoming
    result['closed'] = True
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'result.json', result)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.capture, args.output))
