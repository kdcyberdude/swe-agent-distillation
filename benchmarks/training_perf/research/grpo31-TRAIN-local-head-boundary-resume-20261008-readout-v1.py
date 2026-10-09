"""Strict archived head boundary readout using retained represented FP64 vectors."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo31-TRAIN-local-head-boundary-resume-20261008'
HELD = HERE / (PREFIX + '-CPU-preparation-v1.json')
ACTUAL = HERE / (PREFIX + '-CPU-admitted-plan-v1.json')
READER = HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-readout-v2.py'
READER_SHA = '71096fd2c45bdc42ee90ecbbc10c768a6df2e038c37225959388f46229b343a4'
VARIANTS = ('original_BF16_control', 'FP32_head_TF32_off_BF16_input_gradient')
THRESHOLDS = {'relative_L2': .005, 'cosine_min': .99998,
              'max_abs_over_RMS_original_diagnostic': .05, 'selected_logprob_abs_nats': .02}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def pinned(link):
    require(sha(link['path']) == link['sha256'], 'Pinned actual head evidence changed: ' + link['path'])
    return Path(link['path'])


def inventory(sources):
    result = []
    for name, module in sorted(sys.modules.copy().items()):
        value = vars(module).get('__file__') if module is not None else None
        if not value:
            continue
        require(isinstance(value, str) and Path(value).is_absolute(), 'Actual import file must be absolute: ' + name)
        path = Path(value).resolve()
        if not path.is_relative_to(ROOT) or path.is_relative_to(ROOT / 'benchmarks/.venv'):
            continue
        require(path.is_file() and sources.get(str(path)) == sha(path), 'Unpinned repository import: ' + name)
        result.append({'module': name, 'path': str(path), 'sha256': sources[str(path)]})
    require(not any(name.split('.')[0] in ('torch', 'vllm', 'transformers', 'requests', 'httpx')
                    for name in sys.modules), 'CPU readout imports no model or HTTP framework')
    return result


def tensor_header(path):
    with Path(path).open('rb') as stream:
        length, = struct.unpack('<Q', stream.read(8))
        require(length <= 65536, 'Bounded actual tensor header')
        return json.loads(stream.read(length)), 8 + length


def archive(plan):
    gpu = read(pinned(plan['GPU_admitted_plan']))
    manifest = read(pinned(plan['GPU_manifest']))
    review = pinned(plan['GPU_source_admission'])
    held_gpu = read(pinned(plan['GPU_preparation']))
    job_path = Path(plan['GPU_job_path'])
    job = read(job_path / 'job.json')
    launch = read(job_path / 'launch.json')
    receipt = read(job_path / 'receipt.json')
    require(job == manifest and gpu['root_source_admission'] == plan['GPU_source_admission']
            and gpu['default_off'] is False and gpu['dispatch_admitted'] is True
            and set(gpu) - set(held_gpu) == {'root_source_admission'}, 'Original actual GPU root admission')
    for key, value in held_gpu.items():
        if key not in ('default_off', 'dispatch_admitted', 'source_sha256'):
            require(gpu[key] == value, 'Protected actual GPU field: ' + key)
    for key in ('gpus', 'kind', 'diagnostic_timing', 'timeout_seconds', 'cpu_threads', 'max_ram_gib',
                'max_gpu_memory_mib', 'environment', 'command'):
        require(job[key] == held_gpu['queue_manifest_preparation'][key], 'Original queued operation contract: ' + key)
    require(job['root_authorized_once'] is True and job['dispatch_allowed'] is True
            and job['gpus'] == [1] and job['cpu_threads'] == 2 and job['max_ram_gib'] == 16
            and job['timeout_seconds'] == 150 and job['max_gpu_memory_mib'] == {'1': 12288}
            and job['source_sha256'] == {**gpu['source_sha256'], plan['GPU_admitted_plan']['path']: plan['GPU_admitted_plan']['sha256']}
            and launch['source_sha256'] == job['source_sha256'], 'Exact bounded actual queue/source closure')
    require(all(gpu['source_sha256'].get(key) == value for key, value in held_gpu['source_sha256'].items()), 'Held source closure retained')
    for name, digest in job['source_sha256'].items():
        require(sha(name) == digest and sha(job_path / 'sources' / digest) == digest, 'Actual and archived source: ' + name)
    command = [str(job_path / 'worker') if value == '{output}' else value for value in job['command']]
    require(launch['command'] == receipt['command'] == command and launch['gpus'] == receipt['gpus'] == [1]
            and launch['uuids'] == [plan['gpu_uuid']] and len(launch['cores']) == 2
            and launch['job_sha256'] == sha(job_path / 'job.json')
            and launch['boot_id'] == plan['capture_boot_id']
            and launch['environment']['CUDA_VISIBLE_DEVICES'] == plan['gpu_uuid']
            and all(launch['environment'][key] == '2' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
            and receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and 0 < receipt['wall_seconds'] <= 150, 'Actual closed original queue launch/receipt/device geometry')
    require(Path(plan['actual_capture']['path']) == job_path / 'worker/result.json', 'Exact earned actual capture path')
    actual = read(pinned(plan['actual_capture']))
    require(actual['schema'] == 'grpo31_actual_local_head_boundary_capture_v1'
            and actual['status'] == 'ACTUAL_LOCAL_HEAD_BOUNDARIES_CAPTURED'
            and actual['actual_native_capture'] == gpu['actual_capture']
            and actual['actual_reference_vectors'] == gpu['actual_reference_vectors']
            and actual['incoming_selected_logprob_gradient'] == 1.0
            and actual['original_selected_logprobs_source_unchanged'] is True
            and actual['FP32_head_TF32_allowed'] is False and actual['BF16_reduced_precision_reduction_allowed'] is False
            and actual['GPU_peak_allocated_bytes'] <= 12288 * 2**20 and actual['wall_seconds'] <= 120
            and actual['LLM_engine_loads'] == actual['HTTP_requests'] == actual['new_rollouts'] == actual['optimizer_steps'] == 0,
            'Actual bounded original head operation only')
    lease = actual['queue_lease']
    locks = {str(ROOT / 'grpo_workstation_lab/orchestration/lease.lock'),
             str(ROOT / 'grpo_workstation_lab/orchestration/gpu-leases' / (plan['gpu_uuid'] + '.lock'))}
    require(lease['job_sha256'] == sha(job_path / 'job.json')
            and lease['plan_sha256'] == plan['GPU_admitted_plan']['sha256']
            and set(lease['inherited_locks']) == locks
            and len(set(lease['inherited_locks'].values())) == 2
            and all(type(fd) is int and fd >= 0 for fd in lease['inherited_locks'].values()), 'Retained exact original inherited lease witness')
    require([(row['variant'], row['action_index']) for row in actual['rows']]
            == [(variant, action) for variant in VARIANTS for action in (0, 109)], 'Both prescribed variants and fixed actions exactly once')
    native = read(pinned(actual['actual_native_capture']))
    for row in actual['rows']:
        original = next(value for value in native['rows'] if value['action_index'] == row['action_index'])
        require(row['selected_token_id'] == original['selected_token_id'] and row['actual_cotangent_cast_verified'] is True
                and row['actual_head_call_count'] == 2 and row['gradient_BF16_final'] is True
                and row['gZ_before_cast_dtype'] == 'torch.float32', 'Real unchanged checkpoint/hooks/unit incoming/committed token')
        payload = pinned(row['payload'])
        require(payload.parent == job_path / 'worker' and payload.stat().st_size <= 8 * 2**20, 'Actual bounded local operand path')
        header, offset = tensor_header(payload)
        expected = {'hidden_BF16': ('BF16', [1, 5376]), 'local_pre_logits': ('BF16' if row['variant'] == VARIANTS[0] else 'F32', [1, 262144]),
                    'gZ_before_float_backward_cast_FP32': ('F32', [1, 262144]),
                    'gZ_after_float_backward_cast': ('BF16' if row['variant'] == VARIANTS[0] else 'F32', [1, 262144]),
                    'gH_BF16': ('BF16', [1, 5376]), 'selected_logprob_FP32': ('F32', [1])}
        require(set(header) - {'__metadata__'} == set(expected), 'All and only actual boundary tensors')
        for key, (dtype, shape) in expected.items():
            item = header[key]
            require(item['dtype'] == dtype and item['shape'] == shape and 0 <= item['data_offsets'][0] < item['data_offsets'][1]
                    and offset + item['data_offsets'][1] <= payload.stat().st_size, 'Exact represented operand dtype/shape/range: ' + key)
    for item in actual['local_import_inventory']:
        require(gpu['source_sha256'].get(item['path']) == item['sha256'] == sha(item['path']), 'Actual GPU imported source pin')
    return actual, native, {'job': {'path': str(job_path / 'job.json'), 'sha256': sha(job_path / 'job.json')},
                            'launch': {'path': str(job_path / 'launch.json'), 'sha256': sha(job_path / 'launch.json')},
                            'receipt': {'path': str(job_path / 'receipt.json'), 'sha256': sha(job_path / 'receipt.json')},
                            'GPU_root_review': {'path': str(review), 'sha256': sha(review)}}


def run(path, output):
    began = time.monotonic()
    plan = read(path); held = read(HELD)
    require(path.resolve() == ACTUAL and plan['default_off'] is False and plan['dispatch_admitted'] is True
            and plan['root_authorized_once'] is True and set(plan) - set(held) == {'root_source_admission', 'actual_capture'}, 'Exact one-time root CPU admission')
    for key, value in held.items():
        if key not in ('default_off', 'dispatch_admitted', 'root_authorized_once', 'source_sha256'):
            require(plan[key] == value, 'Protected prospective CPU field: ' + key)
    wanted = {**held['source_sha256'], str(HELD): sha(HELD),
              **{plan[key]['path']: plan[key]['sha256'] for key in ('root_source_admission', 'actual_capture')}}
    require(plan['source_sha256'] == wanted and plan['thresholds'] == THRESHOLDS, 'Exact source closure and original numerical thresholds')
    for name, digest in wanted.items():
        require(sha(name) == digest, 'Pinned CPU source changed: ' + name)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('OPENBLAS_NUM_THREADS') == '2'
            and 1 <= len(os.sched_getaffinity(0)) <= 2 and output.resolve().parent == HERE and not output.exists(), 'Allocated fresh CPU-only math2 readout')
    actual, native, evidence = archive(plan)
    require(sha(READER) == READER_SHA, 'Original frozen FP64 reader helpers')
    spec = importlib.util.spec_from_file_location('_grpo31_boundary_original_reader2', READER)
    reader = importlib.util.module_from_spec(spec); sys.modules[spec.name] = reader; spec.loader.exec_module(reader)
    inventory(wanted)
    resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU head readout120s'))); signal.alarm(120)
    import numpy as np
    vectors = np.load(pinned(plan['reference_vectors']), allow_pickle=False)
    rows = []
    for row in actual['rows']:
        prefix = 'action_' + str(row['action_index']) + '_'; payload = Path(row['payload']['path'])
        values = {key: reader.tensor(payload, key, np).reshape(-1) for key in
                  ('hidden_BF16', 'local_pre_logits', 'gZ_before_float_backward_cast_FP32', 'gZ_after_float_backward_cast', 'gH_BF16', 'selected_logprob_FP32')}
        require(np.array_equal(values['hidden_BF16'], vectors[prefix + 'hidden_BF16']), 'Same captured represented hidden row')
        logits = vectors[prefix + 'ideal_logits_FP64']; capped = vectors[prefix + 'ideal_capped_FP64']
        ideal_gZ = vectors[prefix + 'ideal_FP64_gZ']; ideal_gH = vectors[prefix + 'ideal_FP64_gH']
        z = values['local_pre_logits']; local_capped = 30 * np.tanh(z / 30)
        probability = np.exp(local_capped - local_capped.max()); total = probability.sum(); probability /= total
        conditional_gZ = -probability; conditional_gZ[row['selected_token_id']] += 1.0
        conditional_gZ *= 1 - np.tanh(z / 30)**2
        ideal_score = float(capped[row['selected_token_id']] - capped.max() - np.log(np.exp(capped - capped.max()).sum()))
        before = values['gZ_before_float_backward_cast_FP32']; after = values['gZ_after_float_backward_cast']
        if row['variant'] == VARIANTS[0]:
            bits = before.astype(np.float32).view(np.uint32)
            cast = (((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32).astype(np.float64)
        else:
            cast = before
        require(np.array_equal(cast, after), 'Exact actual pre/post cotangent cast verified on CPU')
        gH = reader.metrics(values['gH_BF16'], ideal_gH, np)
        score_error = abs(float(values['selected_logprob_FP32'].item()) - ideal_score)
        rows.append({'variant': row['variant'], 'action_index': row['action_index'],
                     'selected_token_id': row['selected_token_id'], 'local_head_pre_vs_ideal': reader.metrics(z, logits, np),
                     'local_head_pre_vs_actual_native_pre': reader.metrics(z, vectors[prefix + 'pre_softcap'], np),
                     'gZ_before_cast_vs_ideal': reader.metrics(before, ideal_gZ, np),
                     'gZ_before_cast_vs_FP64_conditional_local_primal': reader.metrics(before, conditional_gZ, np),
                     'gZ_after_cast_vs_before': reader.metrics(after, before, np),
                     'gH_vs_ideal': gH, 'gH_BF16_reference_rounding_floor': reader.metrics(vectors[prefix + 'ideal_gH_BF16_floor_gH'], ideal_gH, np),
                     'selected_logprob_abs_error': score_error, 'selected_logprob_bound_pass': score_error <= .02,
                     'actual_cotangent_cast_reverified': True,
                     'original_gH_repeatability_max_abs_diagnostic': row['original_gH_repeatability_max_abs_diagnostic'],
                     'local_head_gradient_L2_cosine_and_score_pass': gH['original_L2_cosine_diagnostic_pass'] and score_error <= .02,
                     'conditional_actual_gZ_linear_backward_FP64_still_pending': True})
    vectors.close()
    report = {'schema': 'grpo31_actual_head_boundary_retained_FP64_readout_v1', 'status': 'ACTUAL_RETAINED_HEAD_REFERENCE_COMPARISON_REPORTED',
              'actual_capture': plan['actual_capture'], 'archive_evidence': evidence, 'reference_vectors': plan['reference_vectors'],
              'rows': rows, 'head_stream_passes': 0, 'new_ideal_FP64_head_passes': 0,
              'full_policy_native_derivative_qualified': False, '32768_current_backward_fit_qualified': False,
              'real_K6_update_qualified': False, 'quality_qualified': False, 'automatic_qualification': False, 'optimizer_steps': 0,
              'derivative_convention': 'Standard real head/tanh/logsoftmax on identical represented BF16 operands with identity cast VJP; not derivative of the literal floating rounding map.',
              'local_import_inventory': inventory(wanted), 'CPU_affinity': sorted(os.sched_getaffinity(0)),
              'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
              'peak_RSS_bytes': int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:'))) * 1024,
              'wall_seconds': time.monotonic() - began}
    require(report['wall_seconds'] <= 120 and report['peak_RSS_bytes'] <= 512 * 2**20, 'Declared CPU readout cost cap')
    with output.open('x') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False); stream.write('\n')
    signal.alarm(0)
    print(json.dumps({'status': report['status'], 'wall_seconds': report['wall_seconds']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","payload_reads":0,"GPU_HTTP_framework_calls":0}'); return
    require(args.plan is not None and args.output is not None, 'Exact root CPU plan/output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
