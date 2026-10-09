"""Stream FP64 represented-operand head/logsoftmax/VJP references on CPU."""
import argparse
import hashlib
import json
import os
import resource
from pathlib import Path
import struct
import time


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(link):
    require(sha(link['path']) == link['sha256'], 'Captured operand changed: ' + link['path'])
    return Path(link['path'])


def tensor(path, key, np):
    with Path(path).open('rb') as stream:
        length, = struct.unpack('<Q', stream.read(8))
        require(length <= 65536, 'Small captured tensor header required')
        header = json.loads(stream.read(length)); item = header[key]
        start, stop = item['data_offsets']; require(stop - start <= 2**22, 'Single row operand bound')
        stream.seek(8 + length + start); data = stream.read(stop - start)
    if item['dtype'] == 'BF16':
        value = (np.frombuffer(data, dtype='<u2').astype(np.uint32) << 16).view(np.float32)
    else:
        require(item['dtype'] == 'F32', 'Exact captured BF16/FP32 row dtype required')
        value = np.frombuffer(data, dtype='<f4')
    return value.astype(np.float64).reshape(item['shape'])


def metrics(value, reference, np):
    value = value.reshape(-1); reference = reference.reshape(-1)
    require(value.shape == reference.shape and np.isfinite(value).all() and np.isfinite(reference).all(), 'Finite same-shaped represented operands')
    delta = value - reference; norm = float(np.linalg.norm(reference)); rms = norm / len(reference)**.5
    relative = float(np.linalg.norm(delta)) / max(norm, 1e-300)
    cosine = float(np.dot(value, reference)) / max(float(np.linalg.norm(value)) * norm, 1e-300)
    ratios = np.abs(delta) / max(rms, 1e-300)
    worst = np.argsort(ratios)[-12:][::-1]
    return {'relative_L2': relative, 'cosine': cosine, 'max_abs_over_reference_RMS': float(ratios.max()),
        'original_L2_cosine_diagnostic_pass': relative <= .005 and cosine >= .99998,
        'original_max_RMS_diagnostic_pass': float(ratios.max()) <= .05,
        'abs_percentiles': dict(zip(('p50', 'p95', 'p99', 'p999', 'max'), map(float, np.quantile(np.abs(delta), [.5, .95, .99, .999, 1])))),
        'worst12': [{'index': int(i), 'reference': float(reference[i]), 'value': float(value[i]), 'signed_error': float(delta[i])} for i in worst]}


def run(plan_path, result_path, output):
    started = time.monotonic(); plan = json.loads(Path(plan_path).read_text())
    require(plan['root_authorized_once'] is True and plan['optimizer_admission'] is False
        and plan['incoming_selected_logprob_gradient'] == 1.0 and plan['chunk_rows'] == 2048
        and plan['thresholds'] == {'relative_L2': .005, 'cosine_min': .99998, 'max_abs_over_RMS_original_diagnostic': .05,
            'selected_logprob_abs_nats': .02}, 'Exact prospectively declared bounded readout contract required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('OPENBLAS_NUM_THREADS') == '2'
        and len(os.sched_getaffinity(0)) <= 4, 'CPU-only bounded readout allocation required')
    for name, digest in plan['source_sha256'].items(): require(sha(name) == digest, 'Readout source changed')
    require(plan['source_sha256'].get(str(Path(__file__).resolve())) == sha(__file__), 'Readout own source pin')
    require(Path(result_path).resolve() == Path(plan['actual_capture']['path']).resolve(), 'Exact actual capture path')
    checked(plan['actual_capture']); result = json.loads(Path(result_path).read_text())
    require(result['status'] == 'ACTUAL_NATIVE_HEAD_OPERANDS_CAPTURED' and result['stochastic_rollouts'] == 0
        and result['optimizer_steps'] == 0 and [row['action_index'] for row in result['rows']] == plan['target_action_indices'], 'Actual native capture completion/coverage required')
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (min(2**31, hard) if hard != resource.RLIM_INFINITY else 2**31, hard))
    import numpy as np
    rows = []; identity = result['rows'][0]['effective_head']; head = checked(identity)
    require(identity['shape'] == [262144, 5376] and identity['dtype'] == 'BF16'
        and head.stat().st_size == 262144 * 5376 * 2, 'Exact resident effective head payload')
    def weight_block(start):
        require(time.monotonic() - started < 300, 'Declared CPU reference wall bound')
        with head.open('rb') as stream:
            stream.seek(start * 5376 * 2)
            data = stream.read(2048 * 5376 * 2)
        require(len(data) == 2048 * 5376 * 2, 'Complete bounded captured BF16 head block')
        values = np.frombuffer(data, dtype='<u2').reshape(2048, 5376)
        return (values.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    for row in result['rows']:
        require(row['effective_head'] == identity and row['actual_committed_token_verified'] is True, 'Same actual head/commit')
        operands = checked(row['tensor']); local = checked(row['local_VJP'])
        require(row['local_VJP']['incoming_selected_logprob_gradient'] == 1.0, 'Same incoming derivative')
        h = tensor(operands, 'hidden_BF16', np).reshape(-1); logits = np.empty(262144, dtype=np.float64)
        for start in range(0, 262144, 2048):
            w = weight_block(start)
            logits[start:start + 2048] = w @ h
        capped = 30 * np.tanh(logits / 30); maximum = capped.max()
        probability = np.exp(capped - maximum); total = probability.sum(); probability /= total
        token = row['selected_token_id']; logprob = float(capped[token] - maximum - np.log(total))
        gZ = -probability; gZ[token] += 1.0; gZ *= 1 - np.tanh(logits / 30)**2
        gH = np.zeros(5376, dtype=np.float64)
        for start in range(0, 262144, 2048):
            w = weight_block(start)
            gH += gZ[start:start + 2048] @ w
        candidate = tensor(local, 'gH_BF16', np); score = float(tensor(local, 'selected_logprob_FP32', np).item())
        # The BF16 rounding floor is retained separately; it cannot establish
        # mathematical equivalence of the whole policy or excuse all outliers.
        bits = gH.astype(np.float32).view(np.uint32)
        rounded_bits = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16) << 16
        floor = rounded_bits.view(np.float32).astype(np.float64)
        rows.append({'action_index': row['action_index'], 'selected_token_id': token,
            'native_pre_head': metrics(tensor(operands, 'pre_softcap', np), logits, np),
            'native_post_softcap': metrics(tensor(operands, 'post_softcap', np), capped, np),
            'selected_head_custom_VJP': metrics(candidate, gH, np), 'BF16_reference_rounding_floor': metrics(floor, gH, np),
            'FP64_reference_logprob': logprob, 'native_logprob': row['raw_native_logprob'], 'custom_local_logprob': score,
            'native_logprob_abs_error': abs(row['raw_native_logprob'] - logprob), 'custom_logprob_abs_error': abs(score - logprob),
            'selected_logprob_bound_pass': max(abs(row['raw_native_logprob'] - logprob), abs(score - logprob)) <= .02})
    report = {'schema': 'grpo31_native_head_FP64_represented_operation_readout_v1', 'status': 'ACTUAL_OPERATION_REFERENCE_REPORTED',
        'capture': plan['actual_capture'], 'rows': rows, 'wall_seconds': time.monotonic() - started,
        'derivative_convention': 'Standard real-valued head/tanh/logsoftmax Jacobian on identical represented BF16 operands, identity cast VJP convention; not literal derivative of finite rounding map',
        'automatic_qualification': False, 'full_policy_native_derivative_qualified': False,
        'real_K6_update_qualified': False, '32768_current_backward_fit_qualified': False, 'optimizer_steps': 0, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0], 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    with Path(output).open('x') as stream: json.dump(report, stream, sort_keys=True, allow_nan=False); stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--capture', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run: print(json.dumps({'status': 'DEFAULT_OFF', 'GPU_work': False})); return
    require(all((args.plan, args.capture, args.output)), 'Run requires exact root readout plan/capture/output')
    run(args.plan, args.capture, args.output)


if __name__ == '__main__': main()
