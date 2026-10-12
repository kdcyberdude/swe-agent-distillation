"""Default-off actual CUDA W4 Marlin forward/resident BF16 VJP screen.

Synthetic quantized operands only. No model, framework or CUDA access until a
separately root-issued, source-pinned owner permit passes the stdlib gate.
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
PREFIX = 'grpo31-astra-native-cycle-resume-20261011-'
OPERATION = HERE / (PREFIX + 'resident-vjp-v1.py')
OPERATION_SHA = 'c7b3a7cafd6ae7ecbed35cc2105ebdf51d06e2f08df25184f5ef07b945a67b05'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_identity(pid):
    root = Path('/proc') / str(pid)
    fields = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'start_ticks': int(fields[19]),
            'cgroup': (root / 'cgroup').read_text(),
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def admit(args):
    require(args.permit and args.permit_sha256 and args.output, 'Explicit root permit/hash/output required')
    path = Path(args.permit)
    require(path.is_absolute() and path.resolve() == path and 0 < path.stat().st_size <= 65536,
            'Canonical bounded root permit')
    require(sha(path) == args.permit_sha256, 'Permit bytes changed')
    permit = json.loads(path.read_text())
    require(permit['schema'] == 'grpo31_resident_vjp_operation_root_permit_v2'
            and permit['execution_admitted'] is True and permit['synthetic_only'] is True,
            'Separately reviewed operation-only root authority')
    require(permit['parent_identity'] == process_identity(os.getppid()), 'Exact live root-owned parent')
    require(permit['worker_cgroup'] == process_identity(os.getpid())['cgroup'], 'Exact worker cgroup')
    require(permit['expires_unix'] > time.time() and permit['expires_unix'] - time.time() <= 300,
            'Fresh bounded authority')
    require(permit['physical_gpu'] in (0, 1, 5) and permit['gpu_uuid'].startswith('GPU-')
            and os.environ.get('CUDA_VISIBLE_DEVICES') == permit['gpu_uuid'], 'One root-leased5090 UUID; GPU6 excluded')
    require(len(os.sched_getaffinity(0)) == 1 and permit['cpu'] in os.sched_getaffinity(0), 'One root-selected CPU')
    require(permit['wall_seconds'] == 120 and permit['device_additional_bytes'] == 2 * 2**30
            and permit['device_reserve_bytes'] == 2 * 2**30, 'Exact bounded operation cost')
    require(Path(args.output).is_absolute() and Path(args.output).resolve() == Path(args.output)
            and not Path(args.output).exists() and permit['output'] == args.output, 'Fresh exact owned result')
    pins = permit['source_sha256']
    native = HERE.parents[1] / '.venv/lib/python3.12/site-packages/vllm'
    required = {str(Path(__file__).resolve()), str(OPERATION), str(native / '_custom_ops.py'),
                str(native / 'scalar_type.py'), str(native / 'model_executor/layers/quantization/utils/marlin_utils.py')}
    require(required <= set(pins) and pins[str(OPERATION)] == OPERATION_SHA, 'Exact worker/operation source closure')
    require(0 < len(pins) <= 32, 'Bounded complete reviewed source closure')
    total = 0
    for name, digest in pins.items():
        source = Path(name)
        require(source.is_absolute() and source.resolve() == source and source.suffix == '.py', 'Only canonical source pins')
        total += source.stat().st_size
        require(total <= 64 * 2**20 and sha(source) == digest, 'Current exact source pins')
    require(permit['review_sha256'] and permit['library_authority_sha256'] and permit['lease_authority_sha256'],
            'Root must retain independent review/native library/lease authority links')
    return permit


def split_reference(torch, left, right):
    """Different FP32 reduction partition; no higher-precision dtype."""
    result = torch.zeros((left.shape[0], right.shape[1]), device=left.device, dtype=torch.float32)
    for start in range(0, left.shape[1], 256):
        result.add_(left[:, start:start+256] @ right[start:start+256])
    return result


def compare(torch, candidate, reference, alternate, product_sum):
    eps = 1e-30
    difference = (candidate.float() - reference).abs()
    uncertainty = (alternate - reference).abs()
    bound = .02 * product_sum + 1e-5
    stability_bound = .0001 * product_sum + 1e-6
    relative = (candidate.float() - reference).norm() / reference.norm().clamp_min(eps)
    stability = (alternate - reference).norm() / reference.norm().clamp_min(eps)
    finite = bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all()
                  and torch.isfinite(alternate).all() and torch.isfinite(product_sum).all())
    # Reserve measured oracle uncertainty instead of treating FP32 as exact.
    passed = finite and bool(relative <= .01) and bool(stability <= .0001)
    passed = passed and bool((uncertainty <= stability_bound).all()) and bool((difference + uncertainty <= bound).all())
    return {'passed': passed, 'relative_l2': float(relative), 'reference_relative_l2_spread': float(stability),
            'absolute_error_max': float(difference.max()), 'reference_max_spread': float(uncertainty.max()),
            'error_quantiles_50_95_99': [float(x) for x in torch.quantile(difference.flatten(),
                torch.tensor([.5, .95, .99], device=difference.device))],
            'outliers': int((difference + uncertainty > bound).sum()),
            'reference_outliers': int((uncertainty > stability_bound).sum()),
            'max_bound_ratio_with_uncertainty': float(((difference + uncertainty) / bound).max()),
            'near_zero_reference_count': int((reference.abs() <= 1e-5).sum())}


def execute(permit):
    # Root parent supplies an outer timeout too; this is the inner CPU alarm.
    signal.alarm(120)
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision('highest')
    require(torch.cuda.device_count() == 1, 'Only one admitted device visible')
    device = torch.device('cuda', 0)
    free, total = torch.cuda.mem_get_info(device)
    require(free >= 4 * 2**30, '2GiB operation bound plus2GiB reserve before allocating')
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    spec = importlib.util.spec_from_file_location('resident_vjp_operation', OPERATION)
    operation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operation)
    generator = torch.Generator(device=device).manual_seed(20261011)
    n, k = 2048, 5376  # synthetic operation geometry, not an actor fused-QKV claim
    q = torch.randint(0, 16, (n, k), dtype=torch.int32, device=device, generator=generator)
    scales = (torch.rand((n, k//32), device=device, generator=generator) * .125 + .015625).to(torch.bfloat16)
    shifts = torch.arange(8, device=device, dtype=torch.int32) * 4
    packed = torch.sum(q.reshape(n, k//8, 8) << shifts, dim=-1, dtype=torch.int32)
    inverse = ((packed.unsqueeze(-1) >> shifts) & 15).reshape(n, k)
    require(torch.equal(inverse, q), 'Exact uint4 integer pack/inverse on actual GPU')
    # uint4b8 means represented signed integer = stored nibble minus8.
    weight = ((inverse.float() - 8) * scales.float().repeat_interleave(32, dim=1)).to(torch.bfloat16)
    native_q = ops.gptq_marlin_repack(packed.t().contiguous(), size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
    native_scales = marlin.marlin_permute_scales(scales.t().contiguous(), size_k=k, size_n=n, group_size=32, is_a_8bit=False)
    empty = marlin.marlin_make_empty(device)
    workspace = marlin.marlin_make_workspace_new(device)
    del q, inverse, packed
    native_returns = []
    def native_forward(x):
        require(marlin.should_use_atomic_add_reduce(x.shape[0], n, k, device, x.dtype) is False,
                'Original native no-atomic-add route')
        result = marlin.apply_gptq_marlin_linear(x, native_q, native_scales, empty, workspace,
            scalar_types.uint4b8, output_size_per_partition=n, input_size_per_partition=k,
            bias=None, use_fp32_reduce=True, input_dtype=torch.bfloat16)
        native_returns.append(result)
        return result
    apply = operation.build(torch, native_forward, max_rows=64, max_dense_bytes=n*k*2)
    reports = []
    for rows in (1, 2, 6, 64):
        x = torch.randn((rows, k), device=device, dtype=torch.bfloat16, generator=generator).requires_grad_(True)
        incoming = torch.randn((rows, n), device=device, dtype=torch.bfloat16, generator=generator)
        y = apply(x, weight)
        require(len(native_returns) == 1 and torch.equal(y, native_returns.pop()), 'Unchanged actual native forward values')
        y.backward(incoming)
        require(weight.grad is None and x.grad is not None, 'Only original input receives base VJP')
        direct = operation.input_vjp(torch, incoming, weight, max_rows=64, max_dense_bytes=n*k*2)
        require(torch.equal(x.grad, direct), 'Actual autograd equals direct declared VJP')
        xf, wf, gf = x.detach().float(), weight.float(), incoming.float()
        fref, bref = xf @ wf.t(), gf @ wf
        forward = compare(torch, y, fref, split_reference(torch, xf, wf.t()), xf.abs() @ wf.abs().t())
        backward = compare(torch, x.grad, bref, split_reference(torch, gf, wf), gf.abs() @ wf.abs())
        reports.append({'rows': rows, 'forward': forward, 'input_vjp': backward})
        del x, incoming, y, direct, xf, wf, gf, fref, bref
        require(torch.cuda.max_memory_allocated(device) - baseline <= 2 * 2**30, 'Operation allocation bound')
    torch.cuda.synchronize(device)
    require(torch.cuda.mem_get_info(device)[0] >= 2 * 2**30, 'Device reserve after real operation')
    return {'schema': 'grpo31_resident_vjp_synthetic_operation_v2', 'passed': all(
        row['forward']['passed'] and row['input_vjp']['passed'] for row in reports), 'cases': reports,
        'shape_NK': [n, k], 'group_size': 32, 'FP64_calls': 0, 'reference_dtype': 'FP32',
        'represented_operand_dtype': 'BF16', 'actual_native_marlin': True,
        'additional_peak_bytes': torch.cuda.max_memory_allocated(device) - baseline,
        'actual_checkpoint_inverse_qualified': False, 'full_policy_gradient_qualified': False,
        'optimizer_steps': 0, 'full_cycle_qualified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--permit')
    parser.add_argument('--permit-sha256')
    parser.add_argument('--output')
    args = parser.parse_args()
    if not args.execute:
        require(not any((args.permit, args.permit_sha256, args.output)), 'Execution arguments need explicit execute')
        print(json.dumps({'status': 'DEFAULT_OFF', 'framework_imports': 0, 'GPU_calls': 0, 'FP64_calls': 0}))
        return
    permit = admit(args)
    began = time.monotonic()
    try:
        result = execute(permit)
    except Exception as error:
        with Path(args.output).open('x') as stream:
            json.dump({'passed': False, 'error_type': type(error).__name__, 'error': str(error),
                       'elapsed_seconds': time.monotonic()-began, 'permit_sha256': args.permit_sha256}, stream)
        raise
    result.update(elapsed_seconds=time.monotonic()-began, permit_sha256=args.permit_sha256)
    with Path(args.output).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    require(result['passed'], 'Numerical screen failed; retained exact result')


if __name__ == '__main__': main()
