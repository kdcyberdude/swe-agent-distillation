"""Cheap full32K forward resource/timing screen; numerical qualification follows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('One queue-owned GPU required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s forward screen')))
    signal.alarm(180)
    started = time.monotonic()
    metadata = json.loads((args.capture / 'metadata.json').read_text())
    path = args.capture / 'operands.safetensors'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (digest != metadata['sha256'] or metadata['scale'] != 1. or metadata['dropout'] != 0.
            or not metadata['is_causal'] or not metadata['mask_is_none']):
        raise ValueError('Pinned actual causal global capture required')
    import torch
    from safetensors.torch import load_file
    import small_sft_forward_resources as candidate
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    operands = load_file(str(path))
    q, k, v = [operands[name].to('cuda').transpose(1, 2).contiguous() for name in ('query', 'key', 'value')]
    k, v = [t.expand_as(q) for t in (k, v)]
    native = candidate.native()
    native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}
    def control(rows=64, warps=8):
        y, lse = native.forward(torch, q, k, v, tile=rows, columns=64, warps=warps)
        return y, lse, None
    reference, reference_lse, _ = control()
    torch.cuda.synchronize()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(scope='Forward native-difference, raw-byte and timing screen only. Every candidate needs original FP32 forward/backward gates before training; no MFU claim.',
                  GPU_UUID=visible[0], capability=list(torch.cuda.get_device_capability()),
                  torch=torch.__version__, capture_sha256=digest,
                  input_strides=dict(query=list(q.stride()), key=list(k.stride()), value=list(v.stride())),
                  layout='Contiguous BSHD query and zero-head-stride sharedKV, matching the native SFT profile.',
                  configs={**candidate.CONFIGS, **{name: (rows, 64, warps, 512, False)
                           for name, (rows, warps) in native_cases.items()}},
                  kernel_source_sha256=hashlib.sha256(candidate.source().encode()).hexdigest(),
                  native_kernel_source_sha256=hashlib.sha256(native.SOURCE.encode()).hexdigest(), cases={})
    for label in ['control_before', *native_cases, *candidate.CONFIGS, 'control_after']:
        try:
            if label in native_cases:
                rows, warps = native_cases[label]
                fn = lambda rows=rows, warps=warps: control(rows=rows, warps=warps)
            else:
                fn = control if label.startswith('control') else lambda: candidate.forward(torch, q, k, v, case=label)
            y, lse, launch = fn()
            torch.cuda.synchronize()
            error = y.float() - reference.float()
            row = dict(finite=bool(torch.isfinite(y).all() & torch.isfinite(lse).all()),
                       native_relative_L2=float(error.norm() / reference.float().norm()),
                       native_max_absolute_error=float(error.abs().max()),
                       native_byte_exact=dict(Y=torch.equal(y.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)),
                                              LSE=torch.equal(lse.contiguous().view(torch.uint8), reference_lse.contiguous().view(torch.uint8))))
            if launch is not None:
                row['kernel_resources'] = dict(registers=launch.n_regs, spills=launch.n_spills, shared_bytes=launch.metadata.shared)
            del y, lse, error, launch
            samples = []
            for _ in range(5):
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
            if isinstance(error, TimeoutError):
                report['cases'][label] = row
                (args.output / 'partial.json').write_text(json.dumps(report, indent=2) + '\n')
                raise
        report['cases'][label] = row
        report.update(seconds=time.monotonic() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(case=label, **row)), flush=True)


if __name__ == '__main__':
    main()
