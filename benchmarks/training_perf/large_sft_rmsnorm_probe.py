"""Bounded same-input frozen norm derivative checks and operation timing.

Requires small operands captured from a genuine native large SFT update.
Declare the numerical policy in the pinned plan before queue admission.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'grpo_workstation_lab/adapters')]

POLICY = dict(native_and_candidate_FP64_relative_L2=.005,
              candidate_native_relative_L2=.002,
              candidate_native_max_absolute_over_RMS=.02,
              exact_zero_incoming=True, exact_zero_input=True,
              higher_precision_weighting='BF16 incoming-times-weight first, then FP64 derivative')


def metric(torch, actual, reference):
    error = actual.double() - reference.double()
    norm, rms = reference.double().norm(), reference.double().square().mean().sqrt()
    return dict(finite=bool(torch.isfinite(actual).all()),
                relative_L2=float(error.norm() / norm) if float(norm) else float(error.norm()),
                max_absolute_over_RMS=float(error.abs().max() / rms) if float(rms) else float(error.abs().max()),
                mismatched_coordinates=int((actual != reference).sum()))


def oracle(torch, inputs, weight, incoming):
    values = inputs.double()
    gradient = (incoming * weight).double() if weight is not None else incoming.double()
    r = torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    return gradient * r - values * r.pow(3) * (gradient * values).mean(-1, keepdim=True)


def native_vjp(torch, inputs, weight, incoming):
    with torch.enable_grad():
        x = inputs.detach().requires_grad_()
        values = x.float()
        output = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        if weight is not None:
            output = output.to(inputs.dtype) * weight
        return torch.autograd.grad(output.to(inputs.dtype), x, incoming)[0]


def time_operation(torch, function):
    function()
    torch.cuda.synchronize()
    values = []
    for _ in range(3):
        start = time.monotonic()
        result = function()
        torch.cuda.synchronize()
        values.append(time.monotonic() - start)
        del result
    return dict(seconds=values, median_seconds=statistics.median(values))


def run(plan, output):
    import torch
    from safetensors.torch import load_file
    import large_sft_rmsnorm as candidate
    assert plan['policy'] == POLICY and len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 1
    assert 0 <= plan['gpu'] < 6 and plan['maximum_rows'] == 32768
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    assert actual == plan['uuid'].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for record in plan['captures']:
        path = Path(record['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
        tensors = load_file(str(path), device='cuda:0')
        x, go = (tensors[k].unsqueeze(0) for k in ('inputs', 'incoming'))
        weight = tensors.get('weight')
        reference = oracle(torch, x, weight, go)
        native = native_vjp(torch, x, weight, go)
        fused = candidate.vjp(torch, x, weight, go)
        comparisons = dict(native_FP64=metric(torch, native, reference),
                           candidate_FP64=metric(torch, fused, reference),
                           candidate_native=metric(torch, fused, native))
        passed = all(comparisons[k]['finite'] and comparisons[k]['relative_L2'] <= .005
                     for k in ('native_FP64', 'candidate_FP64'))
        passed &= comparisons['candidate_native']['relative_L2'] <= .002
        passed &= comparisons['candidate_native']['max_absolute_over_RMS'] <= .02
        zero_incoming = candidate.vjp(torch, x, weight, torch.zeros_like(go))
        zero_input = candidate.vjp(torch, torch.zeros_like(x), weight, go)
        wanted = ((go * weight).float() if weight is not None else go.float()) * (1e-6 ** -.5)
        zero_input_error = metric(torch, zero_input, wanted.to(torch.bfloat16))
        passed &= bool(zero_incoming.count_nonzero() == 0) and zero_input_error['relative_L2'] <= .002
        # Reuse represented rows at the original full token count for a bounded
        # throughput screen. This is operation timing, never useful32K training.
        xfull = x.repeat(1, (32768 + x.shape[1] - 1) // x.shape[1], 1)[:, :32768].contiguous()
        gfull = go.repeat(1, (32768 + go.shape[1] - 1) // go.shape[1], 1)[:, :32768].contiguous()
        def control():
            result = torch.empty_like(xfull)
            for start in range(0, 32768, 1024):
                result[:, start:start+1024].copy_(native_vjp(
                    torch, xfull[:, start:start+1024], weight, gfull[:, start:start+1024]))
            return result
        timings = dict(native_chunked=time_operation(torch, control),
                       fused=time_operation(torch, lambda: candidate.vjp(torch, xfull, weight, gfull)))
        rows.append(dict(dimension=x.shape[-1], weighted=weight is not None, capture=record,
                         comparisons=comparisons, zero_input=zero_input_error,
                         zero_incoming_nonzero=int(zero_incoming.count_nonzero()), passed=bool(passed),
                         operation_timings=timings))
        del xfull, gfull, reference, native, fused, zero_input, zero_incoming
    result = dict(schema='large_sft_norm_operation_probe_v1', gpu=plan['gpu'], policy=POLICY,
                  source_sha256=plan['source_sha256'], cases=rows, passed=all(r['passed'] for r in rows),
                  performance_MFU_qualified=False, training_quality_qualified=False)
    (output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=result['passed'], cases=len(rows))))
    return result['passed']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(json.loads(args.plan.read_text()), args.output) else 1)


if __name__ == '__main__':
    main()
