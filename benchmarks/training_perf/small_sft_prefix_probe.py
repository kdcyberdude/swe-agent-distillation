"""Bounded actual-input forward timing screen; no training/MFU qualification."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import time

HERE = Path(__file__).resolve().parent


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
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU UUID required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s prefix screen')))
    signal.alarm(180)
    started = time.monotonic()
    metadata = json.loads((args.capture / 'metadata.json').read_text())
    operands = args.capture / 'operands.safetensors'
    digest = hashlib.sha256(operands.read_bytes()).hexdigest()
    if (digest != metadata['sha256'] or metadata['scale'] != 1.
            or metadata['dropout'] != 0. or not metadata['mask_is_none'] or not metadata['is_causal']):
        raise ValueError('Pinned actual causal global capture required')
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(args.output / 'triton-cache')
    os.environ['CUDA_CACHE_PATH'] = str(args.output / 'cuda-cache')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cpu = load_file(str(operands))
    q, k, v = [cpu[name].to('cuda').transpose(1, 2) for name in ('query', 'key', 'value')]
    k, v = [t.expand_as(q) for t in (k, v)]
    candidate = load(HERE / 'small_sft_prefix_forward.py', 'prefix_candidate')
    stream = load(HERE / 'research/small_sft50_bf16_stream_forward.py', 'prefix_control')

    def control():
        return stream.forward(torch, q, k, v, tile=64, columns=64, warps=8)

    reference, reference_lse = control()
    torch.cuda.synchronize()
    report = dict(GPU_UUID=visible[0], capability=list(torch.cuda.get_device_capability()),
                  capture_sha256=digest, length=q.shape[1], cases={},
                  scope='Forward timing/native difference screen only; no FP32 backward, training quality or sustained MFU claim.')
    cases = [('control_before', None, None), ('q512h1', 512, 1), ('q1024h1', 1024, 1),
             ('q2048h1', 2048, 1), ('q1024h2', 1024, 2), ('q1024h4', 1024, 4),
             ('control_after', None, None)]
    for label, chunk, heads in cases:
        try:
            fn = control if chunk is None else lambda: candidate.forward(torch, q, k, v, query_chunk=chunk, heads=heads)
            y, lse = fn()
            torch.cuda.synchronize()
            delta = y.float() - reference.float()
            row = dict(finite=bool(torch.isfinite(y).all() & torch.isfinite(lse).all()),
                       control_relative_L2=float(delta.norm() / reference.float().norm()),
                       max_absolute_error=float(delta.abs().max()),
                       max_lse_delta=float((lse - reference_lse[..., :q.shape[1]]).abs().max()))
            del y, lse, delta
            samples = []
            for _ in range(3):
                begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                result = fn()
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end) / 1000)
                del result
            row.update(seconds=samples, median_seconds=statistics.median(samples))
        except Exception as error:
            row = dict(failed=type(error).__name__ + ': ' + str(error))
        report['cases'][label] = row
        report.update(seconds=time.monotonic() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(case=label, **row)), flush=True)


if __name__ == '__main__':
    main()
