"""Bounded real-input D512 FlexAttention numerical and timing screen."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
POLICY = dict(forward_relative_L2_max=.01, gradient_relative_L2_max=.02,
              forward_max_error_over_reference_peak=.10,
              gradient_max_error_over_reference_peak=.20)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('540s D512 screen deadline')))
    signal.alarm(230)
    started = time.monotonic()
    metadata = json.loads((args.capture / 'metadata.json').read_text())
    path = args.capture / 'operands.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (digest != metadata['sha256'] or metadata['scale'] != 1.
            or metadata['dropout'] != 0. or not metadata['mask_is_none'] or not metadata['is_causal']):
        raise ValueError('Pinned actual global capture required')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU required')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(18 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    cpu = load_file(str(path))
    q, k, v, incoming = (cpu[name].to('cuda') for name in ('query', 'key', 'value', 'incoming'))
    length = q.shape[2]
    reference = load(HERE / 'sft_mfu_20261013/attention_probe.py', 'sft30_reference')
    reference.POLICY.update(POLICY)
    native = load(HERE.parent / 'small_sft_global_attention.py', 'sft30_native').create(
        torch, splits=8 if torch.cuda.get_device_capability()[0] == 8 else 20, enabled=True)
    flex = load(HERE / 'small_sft_util50_score_workspace.py', 'sft30_flex')

    def execute(fn):
        inputs = [tensor.detach().requires_grad_(True) for tensor in (q, k, v)]
        y = fn(*inputs)
        gradients = torch.autograd.grad(y, inputs, incoming)
        return dict(zip(('Y', 'dQ', 'dK', 'dV'), (y.detach(), *(g.detach() for g in gradients))))

    oracle = {name: tensor.cpu() for name, tensor in reference.tiled_reference(
        torch, q, k, v, incoming, window=length).items()}
    control = {name: tensor.cpu() for name, tensor in execute(native).items()}
    comparisons = {'native_vs_FP32': {name: reference.metrics(torch, control[name], oracle[name], name)
                                     for name in oracle}}
    native_pass = all(row['passed'] for row in comparisons['native_vs_FP32'].values())
    timings, failures, passed_tiles = {}, {}, []
    args.output.mkdir(parents=True, exist_ok=True)
    for tile in ((2 if torch.cuda.get_device_capability()[0]==8 else 4),):
        label = str(tile)
        try:
            candidate_fn = flex.create(torch, tile=tile, enabled=True)
            candidate = {name: tensor.cpu() for name, tensor in execute(candidate_fn).items()}
            comparisons[label + '_vs_FP32'] = {name: reference.metrics(torch, candidate[name], oracle[name], name)
                                              for name in oracle}
            passed = native_pass and all(row['passed'] for row in comparisons[label + '_vs_FP32'].values())
            del candidate
            if passed:
                passed_tiles.append(tile)
                samples = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    began = time.monotonic()
                    result = execute(candidate_fn)
                    torch.cuda.synchronize()
                    samples.append(time.monotonic() - began)
                    del result
                timings[label] = samples
        except Exception as error:
            failures[label] = type(error).__name__ + ': ' + str(error)
        # Keep every failed compile/semantic result even if a later tile passes.
        result = dict(passed=bool(passed_tiles), passed_tiles=passed_tiles, policy=POLICY,
                      comparisons=comparisons, timings_seconds=timings, failures=failures,
                      capture_sha256=digest, GPU_UUID=visible[0], length=length,
                      capability=list(torch.cuda.get_device_capability()), seconds=time.monotonic() - started,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        (args.output / f'tile-{tile}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    samples = []
    for _ in range(3):
        torch.cuda.synchronize()
        began = time.monotonic()
        values = execute(native)
        torch.cuda.synchronize()
        samples.append(time.monotonic() - began)
        del values
    timings['native'] = samples
    result.update(timings_seconds=timings, seconds=time.monotonic() - started)
    with (args.output / 'result.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(passed=result['passed'], timings=timings, failures=failures)))
    if not result['passed']:
        raise RuntimeError('D512 FlexAttention screen failed')


if __name__ == '__main__':
    main()
