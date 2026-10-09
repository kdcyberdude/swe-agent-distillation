"""Default-off FP8 forward/input-VJP screen on the successful native v4 fixture."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import time

HERE = Path(__file__).resolve().parent
PREP = HERE / 'low-precision-fp8-fp4-resume-20261009-fp8-screen-held-plan-v1.json'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_plan(prep, plan):
    require(prep['default_off'] and not prep['dispatch_allowed']
            and plan['default_off'] is False and plan['dispatch_allowed'] is True
            and plan['hold_reason'] is None
            and set(plan) - set(prep) == {'root_source_admission'}, 'Pinned root admission required')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Prepared field changed: ' + key)
    require(all(plan['source_sha256'].get(p) == h for p, h in prep['source_sha256'].items()),
            'Prepared source closure changed')
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'}
            and plan['source_sha256'].get(review['path']) == review['sha256'], 'Pinned root review required')


def inherited_leases(root, uuid):
    wanted = {str(root / 'grpo_workstation_lab/orchestration/lease.lock'): 'READ',
              str(root / 'grpo_workstation_lab/orchestration/gpu-leases' / (uuid + '.lock')): 'WRITE'}
    found = {}
    for entry in Path('/proc/self/fd').iterdir():
        try:
            path = os.readlink(entry)
            if path in wanted and any('FLOCK' in line and wanted[path] in line.split()
                                      for line in Path('/proc/self/fdinfo/' + entry.name).read_text().splitlines()
                                      if line.startswith('lock:')):
                found[path] = int(entry.name)
        except FileNotFoundError:
            pass
    require(set(found) == set(wanted), 'Inherited shared LAB and exclusive GPU lease descriptors required')
    return found


def quantize(torch, represented, dtype):
    # No full-size absolute-value temporary; amax is reduced from represented BF16.
    low, high = torch.aminmax(represented)
    amax = torch.maximum(low.abs(), high.abs()).float()
    limit = torch.finfo(dtype).max
    safe_amax = amax.clamp_min(limit / torch.finfo(torch.float32).max)
    scale = torch.where(amax == 0, torch.ones_like(amax),
                        (limit / safe_amax).clamp_max(torch.finfo(torch.float32).max))
    values = represented.float().mul_(scale).clamp_(-limit, limit)
    return values.to(dtype), scale.reciprocal()


def percentiles(values):
    values = sorted(values)
    return {str(p): values[round((len(values) - 1) * p / 100)] for p in (50, 95, 99, 100)}


def discrepancy(torch, actual, retained, chunk_rows):
    # FP32 is limited to diagnostic row chunks; no new reference GEMM is computed.
    count, reference_ss, error_ss, mismatches, violations, nonfinite = 0, 0., 0., 0, 0, 0
    row_errors, outliers, histogram = [], [], [0] * 14
    edges = [0., .001, .002, .004, .008, .016, .032, .064, .128, .256, .512, 1., 2.]
    for start in range(0, retained.shape[0], chunk_rows):
        reference_ss += retained[start:start + chunk_rows].float().square().sum().item()
    rms = math.sqrt(reference_ss / retained.numel())
    bins = torch.tensor(edges, device=retained.device, dtype=torch.float32)
    for start in range(0, retained.shape[0], chunk_rows):
        a, b = actual[start:start + chunk_rows].float(), retained[start:start + chunk_rows].float()
        finite = torch.isfinite(a) & torch.isfinite(b)
        nonfinite += (~finite).sum().item()
        if nonfinite:
            return dict(coordinates_checked=count + b.numel(), nonfinite=nonfinite,
                        relative_L2=None, original_policy_pass=False,
                        remaining_error_metrics='unknown after first nonfinite chunk')
        difference = (a - b).abs()
        error_ss += difference.square().sum().item()
        mismatches += (a != b).sum().item()
        _, exponent = torch.frexp(b.abs())
        ulp = torch.ldexp(torch.ones_like(b), exponent - 8).clamp_min(2. ** -133)
        ulp = torch.where(b == 0, torch.full_like(b, 2. ** -133), ulp)
        violations += (difference > 1.5 * ulp + 1e-6 * rms).sum().item()
        row = (difference.square().sum(1) / b.square().sum(1).clamp_min(1e-30)).sqrt().tolist()
        row_errors.extend(row)
        outliers.extend((value, start + index) for index, value in enumerate(row))
        h = torch.bincount(torch.bucketize(difference.flatten() / max(rms, 1e-30), bins),
                           minlength=len(histogram)).tolist()
        histogram = [x + y for x, y in zip(histogram, h)]
        count += b.numel()
    return dict(coordinates=count, nonfinite=nonfinite, unequal_coordinates=mismatches,
                reference_RMS=rms, relative_L2=math.sqrt(error_ss / max(reference_ss, 1e-30)),
                coordinate_error_over_global_RMS_histogram=dict(edges=edges, counts=histogram),
                row_RMSE_over_reference_row_RMS_percentiles=percentiles(row_errors),
                largest_row_errors=[dict(row=i, relative_RMSE=e) for e, i in sorted(outliers, reverse=True)[:10]],
                original_coordinate_policy_violations=violations,
                original_row_policy_violations=sum(e > .0045 for e in row_errors),
                original_policy_pass=nonfinite == 0 and violations == 0 and max(row_errors) <= .0045)


def quantization_stats(torch, represented, quantized, inverse_scale, chunk_rows):
    zeroed, saturation, nonfinite, count = 0, 0, 0, 0
    limit = torch.finfo(quantized.dtype).max
    for start in range(0, represented.shape[0], chunk_rows):
        source, q = represented[start:start + chunk_rows], quantized[start:start + chunk_rows].float()
        zeroed += ((source != 0) & (q == 0)).sum().item()
        saturation += (q.abs() == limit).sum().item()
        nonfinite += (~torch.isfinite(q)).sum().item()
        count += q.numel()
    return dict(dtype=str(quantized.dtype), coordinates=count, inverse_scale=inverse_scale.item(),
                nonfinite=nonfinite, nonzero_source_rounded_to_zero=zeroed,
                at_format_maximum=saturation, zeroed_fraction=zeroed / count,
                format_maximum_fraction=saturation / count)


def timed(torch, operation, repetitions):
    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    began = time.perf_counter()
    first.record()
    for _ in range(repetitions):
        result = operation()
        del result
    last.record()
    last.synchronize()
    return dict(cuda_ms_per_pair=first.elapsed_time(last) / repetitions,
                wall_ms_per_pair=(time.perf_counter() - began) * 1000 / repetitions)


def run(plan_path, output):
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Bounded FP8 screen120s')))
    signal.setitimer(signal.ITIMER_REAL, 120)
    prep, plan = json.loads(PREP.read_text()), json.loads(plan_path.read_text())
    validate_plan(prep, plan)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == plan['UUID']
            and len(os.sched_getaffinity(0)) == 1, 'One root-leased GPU and one CPU required')
    leases = inherited_leases(Path(plan['root']), plan['UUID'])
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Frozen source changed: ' + path)
    require(sha(plan['fixture']['path']) == plan['fixture']['sha256'], 'Successful native v4 archive changed')
    require(not output.exists(), 'Fresh output directory required')
    output.mkdir()
    result = dict(status='STARTED', created_utc=datetime.now(timezone.utc).isoformat(),
                  plan_sha256=sha(plan_path), worker_sha256=sha(__file__), inherited_leases=leases,
                  numerical_qualification=False, pilot_quality_qualification=False,
                  broader_quality_qualification=False, controlled_training_performance=False,
                  board_energy_joules=None, useful_training_MFU=None,
                  new_FP64_operations=0, new_FP32_reference_GEMMs=0, automatic_promotion=False)
    stage = 'framework_and_actual_fixture'
    try:
        import torch
        from safetensors.torch import load_file
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        require(torch.version.git_version == plan['Torch_git'] and torch.cuda.device_count() == 1,
                'Prepared installed Torch/GPU identity changed')
        require(list(torch.cuda.get_device_capability()) == plan['capability'], 'Prepared GPU family changed')
        for key, value in plan['precision_flags'].items():
            setattr(torch.backends.cuda.matmul, key, value)
        arrays = load_file(plan['fixture']['path'], device='cuda:0')
        for name, shape in plan['shapes'].items():
            require(list(arrays[name].shape) == shape and arrays[name].dtype == torch.bfloat16,
                    'Actual BF16 represented array changed: ' + name)
        x, w, gy = arrays['X'].reshape(7437, 12288), arrays['W'], arrays['gY'].reshape(7437, 1536)
        retained = (arrays['Y'].reshape(7437, 1536), arrays['gX'].reshape(7437, 12288))

        def native():
            return torch.mm(x, w.t()), torch.mm(gy, w)

        stage = 'native_BF16_replay'
        with torch.inference_mode():
            control = native()
            result['native_replay'] = [discrepancy(torch, a, b, 128) for a, b in zip(control, retained)]
            require(all(row['original_policy_pass'] for row in result['native_replay']),
                    'Native replay/captured operation mismatch; FP8 withheld')
            del control
            stage = 'frozen_weight_preparation'
            torch.cuda.synchronize()
            started = time.perf_counter()
            qw, iw = quantize(torch, w, torch.float8_e4m3fn)
            forward_weight = qw.t()
            backward_weight = qw.t().contiguous().t()
            torch.cuda.synchronize()
            result['frozen_weight_preparation'] = dict(wall_ms=(time.perf_counter() - started) * 1000,
                cached_bytes=qw.numel() + backward_weight.numel() + iw.element_size(),
                statistics=quantization_stats(torch, w, qw, iw, 128))

            def candidate():
                qx, ix = quantize(torch, x, torch.float8_e4m3fn)
                qg, ig = quantize(torch, gy, torch.float8_e5m2)
                return (torch._scaled_mm(qx, forward_weight, scale_a=ix, scale_b=iw,
                                         out_dtype=torch.bfloat16, use_fast_accum=False),
                        torch._scaled_mm(qg, backward_weight, scale_a=ig, scale_b=iw,
                                         out_dtype=torch.bfloat16, use_fast_accum=False))

            stage = 'FP8_actual_geometry_and_discrepancy'
            values = candidate()
            result['FP8_versus_retained_BF16'] = [discrepancy(torch, a, b, 128) for a, b in zip(values, retained)]
            del values
            for name, operand, dtype in (('X', x, torch.float8_e4m3fn), ('gY', gy, torch.float8_e5m2)):
                q, inverse = quantize(torch, operand, dtype)
                result.setdefault('dynamic_quantization', {})[name] = quantization_stats(torch, operand, q, inverse, 128)
                del q, inverse
            limits = plan['triage_relative_L2_limits']
            require(all(row['nonfinite'] == 0 and row['relative_L2'] <= limit
                        for row, limit in zip(result['FP8_versus_retained_BF16'], limits)),
                    'Prospective resource-triage cutoff failed; no quality qualification implied')
            stage = 'allocation_inclusive_ABBA_screen'
            for _ in range(3):
                native()
                candidate()
            torch.cuda.synchronize()
            blocks = []
            for block in range(5):
                samples = [timed(torch, arm, 10) for arm in (native, candidate, candidate, native)]
                native_ms = statistics.median(samples[i]['wall_ms_per_pair'] for i in (0, 3))
                candidate_ms = statistics.median(samples[i]['wall_ms_per_pair'] for i in (1, 2))
                blocks.append(dict(block=block, ABBA=samples, wall_ratio=candidate_ms / native_ms))
                result['paired_blocks'] = blocks
                if block == 0 and candidate_ms > native_ms * 1.15:
                    result['early_stop_reason'] = 'Allocation-inclusive FP8 more than15% slower'
                    break
            result['status'] = 'PROVISIONAL_OPERATION_SCREEN_COMPLETE'
            result['median_paired_wall_ratio'] = statistics.median(row['wall_ratio'] for row in blocks)
            result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            result['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    except Exception as exception:
        result.update(status='SCREEN_FAILED', first_error_stage=stage,
                      error=dict(type=type(exception).__name__, message=str(exception)))
        raise
    finally:
        result['worker_seconds'] = time.monotonic() - began
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        with (output / 'screen-result.json').open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path, default=PREP)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        require(args.output is not None, 'Explicit fresh output required')
        run(args.plan, args.output)
    else:
        print('{"dispatch_allowed":false,"framework_imports":0,"GPU_calls":0}')
