"""Default-off full32K candidate FW/VJP with bounded sampled FP32 references.

Sixteen sparse incoming query rows give an exact mathematical full K/V fan-in
reference. This is synthetic operation evidence, never a genuine learner update.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import threading
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
GPU5_UUID = 'GPU-1738707b-dfa6-96df-839a-a291d4272011'
QUERY_ROWS = (0, 1, 255, 256, 510, 511, 512, 513, 1023, 1024, 16383, 16384, 24575, 24576, 32766, 32767)
POLICY = {'tokens': 32768, 'query_heads': 8, 'KV_heads': 1, 'scaling': 1.0,
    'query_rows': list(QUERY_ROWS), 'seed': 32768, 'QK_amplitude': .25, 'V_incoming_amplitude': .03125,
    'incoming': 'same_represented_BF16_sparse16_query_rows', 'FP64_calls': 0, 'TF32': False,
    'GPU_allocator_cap_bytes': 11 * 2**30, 'GPU_added_cap_MiB': 12288, 'host_RSS_cap_bytes': 4 * 2**30,
    'worker_seconds': 180, 'physical_GPU': 5, 'threads': 1, 'output_cap_bytes': 2**30,
    'coordinate_budget': '1.5BF16ULP+1e-6 signal_globalRMS',
    'row_budget': '.0045 row_RMS; exact-zero rows require exact-zero error',
    'reference_resolution': 'FP32 oracle spread<=0.1 coordinate_budget and<=0.1 row_budget',
    'qualified_reference': False, 'synthetic_not_model_capture': True}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def metrics(torch, actual, ref, alternate):
    # BF16 rounding budget reused from the earlier query-tiled attention screen.
    # Both oracles are FP32; spread never enlarges the acceptance tolerance.
    actual, ref, alternate = actual.float(), ref.float(), alternate.float()
    finite = all(bool(torch.isfinite(value).all()) for value in (actual, ref, alternate))
    require(finite, 'Nonfinite signal/reference')
    error, spread = (actual - ref).abs(), (alternate - ref).abs()
    rms = ref.square().mean().sqrt()
    rounded = ref.to(torch.bfloat16).float()
    spacing = torch.pow(2., torch.floor(torch.log2(rounded.abs())).clamp_min(-126) - 7)
    budget = 1.5 * spacing + 1e-6 * rms
    row_rms = ref.square().mean(-1).sqrt()
    row_error, row_spread = error.square().mean(-1).sqrt(), spread.square().mean(-1).sqrt()
    row_budget = .0045 * row_rms
    bad, row_bad = error > budget, row_error > row_budget
    oracle_bad, oracle_row_bad = spread > .1 * budget, row_spread > .1 * row_budget
    ratios = error / budget
    top = ratios.flatten().topk(min(16, ratios.numel())).indices
    outliers = []
    for index in top.cpu().tolist():
        coordinate = tuple(int(x) for x in torch.unravel_index(torch.tensor(index, device=ref.device), ref.shape))
        outliers.append({'index': list(coordinate), 'reference32': float(ref[coordinate]),
            'alternate32': float(alternate[coordinate]), 'actual': float(actual[coordinate]),
            'absolute_error': float(error[coordinate]), 'coordinate_budget': float(budget[coordinate]),
            'reference_spread': float(spread[coordinate]), 'error_over_budget': float(ratios[coordinate])})
    denominator = ref.square().sum()
    relative = float((error.square().sum() / denominator).sqrt()) if float(denominator) else (0. if not bool(error.any()) else None)
    return {'finite': finite, 'elements': ref.numel(), 'relative_L2': relative,
        'coordinate_failures': int(bad.sum()), 'row_failures': int(row_bad.sum()),
        'exact_zero_rows': int((row_rms == 0).sum()),
        'nonzero_error_on_exact_zero_rows': int(((row_rms == 0) & (row_error != 0)).sum()),
        'max_absolute_error': float(error.max()), 'max_error_over_budget': float(ratios.max()),
        'reference_spread_max': float(spread.max()), 'reference_resolution_coordinate_failures': int(oracle_bad.sum()),
        'reference_resolution_row_failures': int(oracle_row_bad.sum()),
        'reference_resolution_pass': not bool(oracle_bad.any()) and not bool(oracle_row_bad.any()),
        'strict_coordinate_and_row_pass': not bool(bad.any()) and not bool(row_bad.any()),
        'worst16_coordinate_budget_ratios': outliers}


def references(torch, q, k, v, incoming, indices, mask):
    # Primary: ordinary full-K FP32 autograd, shared casts/repeat before matmul.
    qr = q.index_select(2, indices).float().detach().requires_grad_()
    kr, vr = (value.float().detach().requires_grad_() for value in (k, v))
    repeated_k, repeated_v = kr.expand(-1, 8, -1, -1), vr.expand(-1, 8, -1, -1)
    probabilities = torch.softmax(qr @ repeated_k.transpose(-1, -2) + mask.float(), -1, dtype=torch.float32)
    output = (probabilities @ repeated_v).transpose(1, 2).contiguous()
    gradients = torch.autograd.grad(output, (qr, kr, vr), incoming.float())
    primary = {'Y': output.detach(), 'gQ': gradients[0], 'gK': gradients[1], 'gV': gradients[2]}
    # Alternate: independently written analytic VJP and ascending head fan-in.
    with torch.no_grad():
        qq, kk, vv = qr.detach(), kr.detach(), vr.detach()
        p = torch.softmax(qq @ kk.transpose(-1, -2) + mask.float(), -1, dtype=torch.float32)
        g = incoming.float().transpose(1, 2)
        dp = g @ vv.transpose(-1, -2)
        ds = p * (dp - (p * dp).sum(-1, keepdim=True))
        ds[:, :, 0, :] = 0  # query0 has exactly one causal key.
        gq = ds @ kk
        gk, gv = torch.zeros_like(kk), torch.zeros_like(vv)
        for head in range(8):
            gk.add_(ds[:, head:head+1].transpose(-1, -2) @ qq[:, head:head+1])
            gv.add_(p[:, head:head+1].transpose(-1, -2) @ g[:, head:head+1])
        alternate = {'Y': (p @ vv).transpose(1, 2).contiguous(), 'gQ': gq, 'gK': gk, 'gV': gv}
    return primary, alternate


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    require(plan['schema'] == 'small_GRPO32K_sparse_reference_probe_v1' and plan['policy'] == POLICY
        and plan['dispatch_allowed'] is True and plan['root_authorized_once'] is True
        and plan['source_review_passed'] is True, 'Separate exact root numerical-probe admission required')
    require(plan['scope'] in ('local', 'global') and plan['worker_sha256'] == sha(__file__), 'Exact scope/source required')
    uuid = plan['gpu_uuid']
    require(uuid == GPU5_UUID
        and os.environ.get('CUDA_VISIBLE_DEVICES') == uuid and ',' not in uuid, 'Root must lease/export only physicalGPU5')
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'expandable_segments:True'
        and len(os.sched_getaffinity(0)) == 1, 'OneCPU/native deterministic workspace/qualified allocator required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned numerical source changed: ' + path)
    require(not output.exists(), 'Fresh numerical output required')
    output.mkdir()
    write(output / 'executed-plan.json', plan)
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s numerical screen')))
    signal.alarm(180)
    stop = threading.Event()

    def watch():
        while not stop.wait(.1):
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:') and int(line.split()[1]) * 1024 > POLICY['host_RSS_cap_bytes']:
                    os.write(2, b'Numerical screen hostRSS exceeded4GiB\n')
                    os._exit(137)

    threading.Thread(target=watch, daemon=True).start()
    result = {'schema': 'small_GRPO32K_sparse_reference_numerical_result_v1', 'status': 'failed',
        'policy': POLICY, 'plan_sha256': sha(plan_path), 'scope': plan['scope'], 'gpu_uuid': uuid,
        'full_model_loaded': False, 'optimizer_steps': 0, 'quality_qualified': False,
        'full_cycle_qualified': False, 'synthetic_not_model_capture': True}
    try:
        import torch
        from safetensors.torch import save_file
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        require(torch.cuda.device_count() == 1 and torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb',
            'Pinned Torch and one visibleGPU required')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.cuda.set_per_process_memory_fraction(POLICY['GPU_allocator_cap_bytes'] / torch.cuda.get_device_properties(0).total_memory)
        candidate_path = HERE / 'e2b-sft-32k-context-resume-20261011-attention-candidate-v1.py'
        spec = importlib.util.spec_from_file_location('_exact32K_numerical_candidate', candidate_path)
        candidate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(candidate)
        core = candidate.create(torch, enabled=True)
        from e2b_attention_candidate_v2_integration import attention_forward as native
        dim, window = (256, 512) if plan['scope'] == 'local' else (512, None)
        generator = torch.Generator(device='cuda').manual_seed(POLICY['seed'])
        def operand(heads, amplitude):
            return torch.randn((1, 32768, heads, dim), dtype=torch.bfloat16, device='cuda', generator=generator).mul_(amplitude).transpose(1, 2)
        q, k, v = operand(8, POLICY['QK_amplitude']), operand(1, POLICY['QK_amplitude']), operand(1, POLICY['V_incoming_amplitude'])
        indices = torch.tensor(QUERY_ROWS, dtype=torch.long, device='cuda')
        sparse = torch.randn((1, 16, 8, dim), dtype=torch.bfloat16, device='cuda', generator=generator).mul_(POLICY['V_incoming_amplitude'])
        incoming = torch.zeros((1, 32768, 8, dim), dtype=torch.bfloat16, device='cuda')
        incoming.index_copy_(1, indices, sparse)
        keys = torch.arange(32768, device='cuda')[None, :]
        allowed = keys <= indices[:, None]
        if window:
            allowed &= indices[:, None] - keys < window
        mask = torch.where(allowed, 0., torch.finfo(torch.bfloat16).min).to(torch.bfloat16)[None, None]
        require(q.stride() == (32768 * 8 * dim, dim, 8 * dim, 1), 'Native token-major Q strides required')
        primary, alternate = references(torch, q, k, v, sparse, indices, mask)
        qq = q.index_select(2, indices).detach().requires_grad_()
        kk, vv = (value.detach().requires_grad_() for value in (k, v))
        module = SimpleNamespace(num_key_value_groups=8, layer_idx=0 if window else 4)
        native_y, _ = native(module, qq, kk, vv, mask, dropout=0., scaling=1., sliding_window=window, softcap=None)
        native_gradients = torch.autograd.grad(native_y, (qq, kk, vv), sparse)
        native_signals = dict(zip(('Y', 'gQ', 'gK', 'gV'), (native_y.detach(), *native_gradients)))
        with torch.no_grad():
            full_y = core.forward(q, k, v, window)
            candidate_y = full_y.index_select(1, indices)
            del full_y
            gq, gk, gv = core.vjp(q, k, v, incoming, window)
            sampled_gq = gq.index_select(2, indices)
            # All unsampled full-Q gradients must be exactly zero; no reference
            # full-score matrix or full-Q FP32 array is needed for this check.
            unsampled_nonzero = 0
            for start in range(0, 32768, 1024):
                part = gq[:, :, start:start+1024, :].clone()
                for row in QUERY_ROWS:
                    if start <= row < start + 1024:
                        part[:, :, row-start, :] = 0
                require(bool(torch.isfinite(part).all()), 'Nonfinite unsampled fullQ gradient')
                unsampled_nonzero += int(torch.count_nonzero(part))
            require(unsampled_nonzero == 0, 'Sparse incoming produced nonzero unsampledQ gradients')
            del gq, incoming
        candidate_signals = dict(zip(('Y', 'gQ', 'gK', 'gV'), (candidate_y, sampled_gq, gk, gv)))
        assessed = {arm: {key: metrics(torch, signals[key], primary[key], alternate[key]) for key in primary}
            for arm, signals in (('native_sampled_rows_full_KV_VJP', native_signals), ('candidate_full32K_sparse_VJP', candidate_signals))}
        resolved = all(value['reference_resolution_pass'] for arm in assessed.values() for value in arm.values())
        passed = all(value['strict_coordinate_and_row_pass'] for arm in assessed.values() for value in arm.values())
        torch.cuda.synchronize()
        tensors = {'input.Q': q, 'input.K': k, 'input.V': v, 'input.sparse_gY': sparse}
        for arm, values in (('reference32', primary), ('alternate32', alternate), ('native', native_signals), ('candidate', candidate_signals)):
            tensors.update({arm + '.' + key: value for key, value in values.items()})
        cpu = {name: value.detach().cpu().contiguous() for name, value in tensors.items()}
        proof = output / 'represented-inputs-and-signals.safetensors'
        save_file(cpu, str(proof))
        require(proof.stat().st_size <= POLICY['output_cap_bytes'], 'Bounded diagnostic artifact exceeded1GiB')
        result.update(status='sampled32K_numerical_screen_pass' if resolved and passed else 'reference_resolution_held' if not resolved else 'strict_numerical_failure_retained',
            reference_resolution_pass=resolved, strict_numerical_pass=passed, metrics=assessed,
            candidate_complete_forward_tokens=32768, candidate_complete_VJP_tokens=32768,
            native_and_reference_query_rows=16, incoming_support_rows=list(QUERY_ROWS),
            unsampled_fullQ_nonzero_elements=unsampled_nonzero, full_KV_fan_in_assessed=True,
            proof={'path': str(proof.resolve()), 'bytes': proof.stat().st_size, 'sha256': sha(proof)},
            tensor_metadata={name: {'dtype': str(value.dtype), 'shape': list(value.shape)} for name, value in cpu.items()},
            qkv_strides=[list(value.stride()) for value in (q, k, v)], operation_ledger=core.ledger,
            FP64_calls=0, numerical_qualification_scope='Only synthetic16row/sparseincoming full32K operation screen; no denseincoming/fullpolicy claim',
            peak_reserved_bytes=torch.cuda.max_memory_reserved(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
        require(result['peak_reserved_bytes'] <= POLICY['GPU_allocator_cap_bytes'], 'GPU allocator cap exceeded')
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        result.update(worker_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            CPU_affinity=sorted(os.sched_getaffinity(0)), worker_sha256=sha(__file__))
        write(output / 'numerical-result.json', result)
        stop.set()
        signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
        return
    require(args.plan and args.output, 'Root plan and create-only output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
