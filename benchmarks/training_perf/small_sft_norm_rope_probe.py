"""Representative full-length BF16 norm/RoPE checks against chunked FP64.

Global raw Q is reconstructed from a retained real native projection capture.
Incoming gradients come from the separately retained global-attention capture.
Local and single-head cases are explicit geometry proxies, not model captures.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rotate(torch, x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def reference(torch, x, weight, cosine, sine, incoming):
    outputs, gradients = [], []
    for start in range(0, x.shape[1], 256):
        end = min(start + 256, x.shape[1])
        with torch.enable_grad():
            z = x[:, start:end].detach().double().requires_grad_(True)
            stat = z.square().mean(-1, keepdim=True) + 1e-6
            n = (z * stat.pow(-.5) * weight.double()).bfloat16()
            y = n * cosine[:, start:end].unsqueeze(2) + rotate(torch, n) * sine[:, start:end].unsqueeze(2)
            dx = torch.autograd.grad(y, z, incoming[:, start:end])[0]
        outputs.append(y.detach().cpu())
        gradients.append(dx.detach().cpu())
    return dict(Y=torch.cat(outputs, 1), dX=torch.cat(gradients, 1).transpose(1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('projection', 'attention', 'weights', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU UUID required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('210s norm/RoPE screen')))
    signal.alarm(210)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(args.output / 'triton-cache')
    os.environ['CUDA_CACHE_PATH'] = str(args.output / 'cuda-cache')
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(14 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    pins = {}
    for directory, filename, field in [(args.projection, 'global_q.safetensors', 'global_q'),
                                       (args.attention, 'operands.safetensors', None),
                                       (args.weights, 'weights.safetensors', None)]:
        metadata = json.loads((directory / 'metadata.json').read_text())
        path = directory / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = metadata[field]['sha256'] if field else metadata['weights_sha256' if filename == 'weights.safetensors' else 'sha256']
        if digest != expected:
            raise ValueError('Retained representative operands changed')
        pins[str(path)] = digest
    metadata = json.loads((args.weights / 'metadata.json').read_text())
    config_path = Path(metadata['config'])
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != metadata['config_sha256']:
        raise ValueError('Native rotary configuration changed')
    config = AutoConfig.from_pretrained(str(config_path.parent), local_files_only=True).text_config
    rotary = gemma.Gemma4TextRotaryEmbedding(config).cuda()
    p = load_file(str(args.projection / 'global_q.safetensors'))
    raw = torch.nn.functional.linear(p['inputs'].cuda(), p['weight'].cuda()).reshape(1, -1, 8, 512)
    del p
    incoming = load_file(str(args.attention / 'operands.safetensors'))['incoming'].cuda()
    if raw.shape != incoming.shape:
        raise ValueError('Representative input/gradient geometry differs')
    weights = load_file(str(args.weights / 'weights.safetensors'))
    operation = load(HERE / 'small_sft_norm_rope.py', 'norm_rope').create(torch, enabled=True)
    norm = load(HERE / 'small_sft_rmsnorm.py', 'norm_rope_native').create(torch, enabled=True)
    metrics = load(HERE / 'research/sft_mfu_20261013/attention_probe.py', 'norm_rope_metrics')
    report = dict(GPU_UUID=visible[0], policy=metrics.POLICY, source_operands=pins, cases={},
                  scope=__doc__, qualification='Operation screen only; actual model-input integration, quality and sustained MFU remain unqualified.')
    for dim, heads in [(512, 8), (256, 8), (512, 1), (256, 1)]:
        label = f'D{dim}H{heads}'
        try:
            x, g = raw[:, :, :heads, :dim], incoming[:, :, :heads, :dim]
            weight = weights['global' if dim == 512 else 'local'].cuda()
            positions = torch.arange(x.shape[1], device='cuda').unsqueeze(0)
            cosine, sine = rotary(x, positions, 'full_attention' if dim == 512 else 'sliding_attention')
            oracle = reference(torch, x, weight, cosine, sine, g)

            def execute(fused):
                leaf = x.detach().requires_grad_(True)
                y = operation(leaf, weight, cosine, sine, 1e-6) if fused else gemma.apply_rotary_pos_emb(
                    norm(leaf, weight, 1e-6), cosine, sine, unsqueeze_dim=2)
                dx = torch.autograd.grad(y, leaf, g)[0]
                return dict(Y=y.detach(), dX=dx.detach().transpose(1, 2))

            row = dict(geometry_proxy=dim != 512 or heads != 8, comparisons={}, timings={})
            for provider in ('native', 'candidate'):
                values = {k: v.cpu() for k, v in execute(provider == 'candidate').items()}
                row['comparisons'][provider] = {k: metrics.metrics(torch, values[k], oracle[k], k) for k in oracle}
                del values
            passed = all(v['passed'] for comparisons in row['comparisons'].values() for v in comparisons.values())
            row['passed'] = passed
            if passed:
                for provider in ('native_before', 'candidate', 'native_after'):
                    samples = []
                    for _ in range(5):
                        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        begin.record()
                        values = execute(provider == 'candidate')
                        end.record()
                        end.synchronize()
                        samples.append(begin.elapsed_time(end) / 1000)
                        del values
                    row['timings'][provider] = samples
            del oracle
        except Exception as error:
            row = dict(failed=type(error).__name__ + ': ' + str(error), passed=False)
        report['cases'][label] = row
        report['seconds'] = time.monotonic() - started
        (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(case=label, passed=row['passed'], timings=row.get('timings'), failed=row.get('failed'))), flush=True)


if __name__ == '__main__':
    main()
