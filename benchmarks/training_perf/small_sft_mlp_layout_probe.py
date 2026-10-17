"""Actual-input BF16/F32 MLP VJP screen for contiguous transpose storage."""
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


def input_vjp(torch, fast, x, incoming, weights, transposes):
    wg, wu, _ = weights
    tg, tu, td = transposes
    g, u = fast.product(torch, x, wg), fast.product(torch, x, wu)
    dm = fast.product(torch, incoming, td)
    fast.gate._kernel[((g.numel() + 511) // 512,)](
        g, u, dm, g, g, u, g.numel(), True, 512, enable_fp_fusion=False)
    del dm
    return fast.product(torch, g, tg) + fast.product(torch, u, tu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU UUID required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('210s MLP layout screen')))
    signal.alarm(210)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(args.output / 'triton-cache')
    os.environ['CUDA_CACHE_PATH'] = str(args.output / 'cuda-cache')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(14 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    fast = load(HERE / 'research/small_sft_util50_bf16_lean_epilogues.py', 'layout_math')
    metrics = load(HERE / 'research/sft_mfu_20261013/attention_probe.py', 'layout_metrics')
    metrics.POLICY.update(forward_relative_L2_max=.01, gradient_relative_L2_max=.02,
                          forward_max_error_over_reference_peak=.1, gradient_max_error_over_reference_peak=.2)
    metadata = json.loads((args.capture / 'metadata.json').read_text())
    report = dict(GPU_UUID=visible[0], capability=list(torch.cuda.get_device_capability()),
                  policy=metrics.POLICY, widths={},
                  scope='Full represented-input frozen MLP VJP only; same BF16 boundaries and sum. One-layer transpose storage, no MFU or training-quality claim. Warm timings exclude packing; cold timings include it.')
    for width, meta in metadata.items():
        path = args.capture / (width + '.safetensors')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not meta['completed'] or digest != meta['sha256']:
            raise ValueError('Complete pinned MLP capture required')
        cpu = load_file(str(path))
        x, incoming = [cpu[n].to('cuda') for n in ('inputs', 'incoming')]
        weights = tuple(cpu[n].to('cuda') for n in ('gate_proj', 'up_proj', 'down_proj'))
        reference = []
        for part, dy in zip(x.split(2048, 1), incoming.split(2048, 1)):
            z = part.float().requires_grad_(True)
            wg, wu, wd = [w.float() for w in weights]
            y = torch.nn.functional.linear(torch.nn.functional.gelu(
                torch.nn.functional.linear(z, wg), approximate='tanh') * torch.nn.functional.linear(z, wu), wd)
            reference.append(torch.autograd.grad(y, z, dy.float())[0].cpu())
        oracle = torch.cat(reference, 1).unsqueeze(1)
        del reference, y, z, wg, wu, wd
        packed = tuple(w.T.contiguous() for w in weights)
        result = dict(capture_sha256=digest, transpose_bytes=sum(t.numel() * t.element_size() for t in packed), cases={})
        report['widths'][width] = result
        chunks = (2048, 8192) if torch.cuda.get_device_capability()[0] == 8 else (4096, 16384)
        for mode, chunk in [(mode, chunk) for chunk in chunks for mode in ('native', 'packed', 'packed_cold')]:
            label = f'{mode}_{chunk}'
            def execute():
                transpose = tuple(w.T.contiguous() for w in weights) if mode == 'packed_cold' else packed
                pieces = [fast.input_vjp(torch, part, dy, *weights) if mode == 'native' else
                          input_vjp(torch, fast, part, dy, weights, transpose)
                          for part, dy in zip(x.split(chunk, 1), incoming.split(chunk, 1))]
                return torch.cat(pieces, 1)
            try:
                actual = execute()
                comparison = metrics.metrics(torch, actual.cpu().unsqueeze(1), oracle, 'dX')
                native = torch.cat([fast.input_vjp(torch, part, dy, *weights) for part, dy in
                                    zip(x.split(chunk, 1), incoming.split(chunk, 1))], 1)
                exact = torch.equal(actual, native)
                del actual, native
                samples = []
                if comparison['passed']:
                    for _ in range(3):
                        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        begin.record()
                        actual = execute()
                        end.record()
                        end.synchronize()
                        samples.append(begin.elapsed_time(end) / 1000)
                        del actual
                row = dict(comparison=comparison, native_bit_exact=exact, seconds=samples)
            except Exception as error:
                row = dict(failed=type(error).__name__ + ': ' + str(error))
            result['cases'][label] = row
            report['seconds'] = time.monotonic() - started
            (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps(dict(width=width, case=label, seconds=row.get('seconds'), failed=row.get('failed'), exact=row.get('native_bit_exact'))), flush=True)
        del x, incoming, weights, packed, oracle, cpu


if __name__ == '__main__':
    main()
