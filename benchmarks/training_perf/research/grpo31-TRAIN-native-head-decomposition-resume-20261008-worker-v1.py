"""Held conditional head-rounding diagnostics on the actual retained BF16 operands."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
READER = HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-readout-v2.py'
READER_SHA = '71096fd2c45bdc42ee90ecbbc10c768a6df2e038c37225959388f46229b343a4'
THRESHOLDS = {'relative_L2': .005, 'cosine_min': .99998,
              'max_abs_over_RMS_original_diagnostic': .05, 'selected_logprob_abs_nats': .02}
STAGES = ('ideal_FP64', 'native_pre_FP64', 'native_post_hybrid_FP64',
          'native_pre_FP32_simulation', 'simulated_gZ_BF16_cast')


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(link):
    require(sha(link['path']) == link['sha256'], 'Changed actual source: ' + link['path'])
    return Path(link['path'])


def local_import_inventory(sources):
    inventory = []
    for name, module in sorted(sys.modules.copy().items()):
        location = getattr(module, '__file__', None)
        if not location:
            continue
        path = Path(location).resolve()
        if not path.is_relative_to(ROOT) or path.is_relative_to(ROOT / 'benchmarks/.venv'):
            continue
        require(str(path) in sources and sha(path) == sources[str(path)],
                'Unpinned repository module import: ' + name)
        inventory.append({'module': name, 'path': str(path), 'sha256': sources[str(path)]})
    require(not any(name.split('.')[0] in ('torch', 'vllm', 'transformers', 'requests', 'httpx')
                    for name in sys.modules), 'CPU diagnostic imports no model/HTTP framework')
    return inventory


def run(plan_path, output):
    began = time.monotonic()
    plan = json.loads(plan_path.read_text())
    require(plan['root_authorized_once'] is True and plan['dispatch_admitted'] is True
            and plan['default_off'] is False and plan['optimizer_admission'] is False
            and plan['thresholds'] == THRESHOLDS and plan['incoming_selected_logprob_gradient'] == 1.0
            and plan['chunk_rows'] == 2048 and plan['target_action_indices'] == [0, 109],
            'Exact separately root-admitted held operation contract required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('OPENBLAS_NUM_THREADS') == '2'
            and 1 <= len(os.sched_getaffinity(0)) <= 2, 'Allocated CPU-only math2 readout required')
    require(output.resolve().parent == HERE and not output.exists(), 'Fresh append-only report required')
    vectors_path = output.with_suffix('.npz')
    require(not vectors_path.exists(), 'Fresh retained vector artifact required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Changed pinned source: ' + path)
    require(plan['source_sha256'].get(str(Path(__file__).resolve())) == sha(__file__)
            and plan['source_sha256'].get(str(READER)) == READER_SHA, 'Own and frozen reader source pins')
    require(plan['source_sha256'].get(plan['root_source_admission']['path'])
            == plan['root_source_admission']['sha256'], 'Separate root diagnosis review must be in source closure')
    pinned(plan['root_source_admission'])
    spec = importlib.util.spec_from_file_location('_grpo31_native_head_frozen_reader2', READER)
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    local_import_inventory(plan['source_sha256'])
    capture = json.loads(pinned(plan['actual_capture']).read_text())
    prior = json.loads(pinned(plan['actual_FP64_readout']).read_text())
    require(capture['status'] == 'ACTUAL_NATIVE_HEAD_OPERANDS_CAPTURED'
            and capture['stochastic_rollouts'] == capture['optimizer_steps'] == 0
            and [row['action_index'] for row in capture['rows']] == [0, 109]
            and prior['capture'] == plan['actual_capture']
            and prior['status'] == 'ACTUAL_OPERATION_REFERENCE_REPORTED', 'Genuine retained operation evidence')
    resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU300s')))
    signal.alarm(300)
    import numpy as np
    local_import_inventory(plan['source_sha256'])

    def bf16_round(value):
        bits = np.asarray(value, dtype=np.float32).view(np.uint32)
        rounded = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16) << 16
        return rounded.view(np.float32).astype(np.float64)

    def cotangent(logits, capped, token, dtype):
        z = np.asarray(logits, dtype=dtype)
        c = np.asarray(capped, dtype=dtype)
        tangent = np.tanh(z / dtype(30))
        probability = np.exp(c - c.max())
        total = probability.sum(dtype=dtype)
        probability /= total
        score = float(c[token] - c.max() - np.log(total))
        gradient = -probability
        gradient[token] += dtype(1)
        gradient *= dtype(1) - tangent * tangent
        return gradient.astype(np.float64), score

    rows = capture['rows']
    identity = rows[0]['effective_head']
    head = pinned(identity)
    require(identity['dtype'] == 'BF16' and identity['shape'] == [262144, 5376]
            and head.stat().st_size == 2818572288
            and all(row['effective_head'] == identity and row['actual_committed_token_verified'] is True
                    and row['local_VJP']['incoming_selected_logprob_gradient'] == 1.0 for row in rows),
            'Exact common effective head, actual commits and incoming unit derivative')
    retained = {}
    hidden = []
    for row in rows:
        operands = pinned(row['tensor'])
        local = pinned(row['local_VJP'])
        prefix = 'action_' + str(row['action_index']) + '_'
        for key in ('hidden_BF16', 'pre_softcap', 'post_softcap'):
            retained[prefix + key] = reader.tensor(operands, key, np).reshape(-1)
        retained[prefix + 'actual_local_gH'] = reader.tensor(local, 'gH_BF16', np).reshape(-1)
        hidden.append(retained[prefix + 'hidden_BF16'])
    hidden = np.stack(hidden, axis=1)

    def block(start):
        require(time.monotonic() - began < 300, 'Declared CPU time bound')
        with head.open('rb') as stream:
            stream.seek(start * 5376 * 2)
            data = stream.read(2048 * 5376 * 2)
        require(len(data) == 2048 * 5376 * 2, 'Complete bounded head block')
        values = np.frombuffer(data, dtype='<u2').reshape(2048, 5376)
        return (values.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    # Both rows share each block. A second pass is necessary because full-vocab
    # probabilities depend on all logits; every cotangent variant shares it.
    logits = np.empty((262144, 2), dtype=np.float64)
    for start in range(0, 262144, 2048):
        weights = block(start)
        logits[start:start + 2048] = weights @ hidden
    scores = []
    cotangents = np.empty((262144, len(STAGES) * 2), dtype=np.float64)
    for index, row in enumerate(rows):
        prefix = 'action_' + str(row['action_index']) + '_'
        token = row['selected_token_id']
        ideal = logits[:, index]
        native_pre = retained[prefix + 'pre_softcap']
        native_post = retained[prefix + 'post_softcap']
        capped_ideal = 30 * np.tanh(ideal / 30)
        capped_native_pre = 30 * np.tanh(native_pre / 30)
        native_pre32 = native_pre.astype(np.float32)
        capped32 = np.tanh(native_pre32 / np.float32(30)) * np.float32(30)
        variants = [cotangent(ideal, capped_ideal, token, np.float64),
                    cotangent(native_pre, capped_native_pre, token, np.float64),
                    cotangent(native_pre, native_post, token, np.float64),
                    cotangent(native_pre32, capped32, token, np.float32)]
        variants.append((bf16_round(variants[-1][0]), variants[-1][1]))
        retained[prefix + 'ideal_logits_FP64'] = ideal.copy()
        retained[prefix + 'ideal_capped_FP64'] = capped_ideal
        scores.append({name: score for name, (_, score) in zip(STAGES, variants)})
        for stage_index, (name, (gradient, _)) in enumerate(zip(STAGES, variants)):
            cotangents[:, index * len(STAGES) + stage_index] = gradient
            retained[prefix + name + '_gZ'] = gradient
    gradients = np.zeros((5376, len(STAGES) * 2), dtype=np.float64)
    for start in range(0, 262144, 2048):
        weights = block(start)
        gradients += weights.T @ cotangents[start:start + 2048]
    reports = []
    for index, row in enumerate(rows):
        prefix = 'action_' + str(row['action_index']) + '_'
        reference = gradients[:, index * len(STAGES)]
        actual = retained[prefix + 'actual_local_gH']
        values = {name: gradients[:, index * len(STAGES) + i] for i, name in enumerate(STAGES)}
        values['simulated_final_gH_BF16_cast'] = bf16_round(values['simulated_gZ_BF16_cast'])
        values['ideal_gH_BF16_floor'] = bf16_round(reference)
        for name, value in values.items():
            retained[prefix + name + '_gH'] = value
        original_row = next(item for item in prior['rows'] if item['action_index'] == row['action_index'])
        reports.append({'action_index': row['action_index'], 'selected_token_id': row['selected_token_id'],
            'conditional_stage_logprobs': scores[index],
            'prior_FP64_logprob_repeatability_delta': scores[index]['ideal_FP64'] - original_row['FP64_reference_logprob'],
            'gH_stages_vs_ideal_FP64': {name: reader.metrics(value, reference, np) for name, value in values.items()},
            'actual_local_gH_vs_each_conditional_stage': {name: reader.metrics(actual, value, np) for name, value in values.items()},
            'original_actual_local_gH_vs_ideal': reader.metrics(actual, reference, np)})
    with vectors_path.open('xb') as stream:
        np.savez(stream, **retained)
    require(vectors_path.stat().st_size <= 64 * 2**20, 'Declared retained vector artifact ceiling')
    inventory = local_import_inventory(plan['source_sha256'])
    report = {'schema': 'grpo31_actual_head_conditional_decomposition_v1', 'status': 'ACTUAL_CONDITIONAL_HEAD_DIAGNOSTICS_REPORTED',
        'actual_capture': plan['actual_capture'], 'actual_prior_FP64_readout': plan['actual_FP64_readout'],
        'rows': reports, 'retained_vectors': {'path': str(vectors_path), 'sha256': sha(vectors_path), 'bytes': vectors_path.stat().st_size},
        'head_stream_passes': 2, 'head_stream_bytes': 2 * identity['bytes'], 'rows_and_all_variants_share_each_head_block': True,
        'scope': 'Conditional numerical decomposition, not capture of local custom logits or gZ. '
                 'Native-post probabilities with native-pre tanh derivative are an explicit hybrid. '
                 'NumPy FP32 simulation is not the actual GPU backward. BF16 represented hidden has no additional input cast.',
        'missing_exact_local_boundary_witnesses': ['actual local BF16 head pre-logits', 'actual local FP32 head cotangent before cast',
                                                  'actual local BF16 head cotangent after cast'],
        'original_actual_local_gH_tolerance_failure_preserved': True,
        'automatic_qualification': False, 'full_policy_native_derivative_qualified': False,
        '32768_current_backward_fit_qualified': False, 'real_K6_update_qualified': False,
        'quality_qualified': False, 'optimizer_steps': 0, 'stochastic_rollouts': 0,
        'local_import_inventory': inventory, 'NumPy_version': np.__version__,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'AS_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'wall_seconds': time.monotonic() - began}
    require(report['peak_RSS_bytes'] <= 512 * 2**20 and report['wall_seconds'] <= 300, 'Declared CPU RSS/wall ceilings')
    with output.open('x') as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps({'status': report['status'], 'wall_seconds': report['wall_seconds']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0,"payload_reads":0}')
        return
    require(args.plan is not None and args.output is not None, 'Exact admitted plan/output required')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
