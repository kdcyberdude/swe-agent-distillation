"""Default-off consistent-score normalization attribution; original gV gates stay.

NumPy is loaded only after explicit root CPU admission. No Torch, GPU, model,
training, throughput, full-VJP qualification or automatic promotion.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from sft31_probability_path_operation_resume_20261008 import (
    HERE, ROOT, PREP, ADMITTED, ARMS, KEYS, COORDINATES, TARGET, BUDGET,
    require, read, sha,
)
from sft31_deterministic_attention_readout_resume_20261008 import header

CPU_PREP = HERE / 'sft31-probability-path-readout-resume-20261008-preparation-v1.json'
CPU_ADMITTED = HERE / 'sft31-probability-path-readout-resume-20261008-admitted-plan-v2.json'
MANIFEST = HERE / 'sft31-probability-path-resume-20261008-manifest-v2.json'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_probability_path_resume_20261008_gpu1_v2'
CPU_BUDGET = {'threads': 2, 'RAM_GiB': 2, 'worker_seconds': 110, 'external_seconds': 120}
SAME_SCORE_PAIRS = {
    'control_scores': ('control', ARMS[2]),
    'tc_scores': ('tc', ARMS[3]),
}


def root_plan_contract(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True,
        'Exact prospective operation/root flags')
    require(set(plan) - set(prep) == {'root_source_admission'}, 'Exact operation root additions')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256'):
            require(plan[key] == value, 'Protected original operation field: ' + key)
    require(all(plan['source_sha256'].get(k) == v for k, v in prep['source_sha256'].items()),
        'Original operation source pins omitted/replaced')
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and plan['source_sha256'].get(review['path']) == review['sha256'],
        'Root source review must be in actual closure')


def manifest_contract(manifest, launch, receipt):
    command = [str(ROOT / 'benchmarks/.venv/bin/python'),
        str(HERE / 'sft31_probability_path_operation_resume_20261008.py'),
        '--run', '--plan', str(ADMITTED), '--output', '{output}']
    expanded = [x.replace('{output}', str(JOB / 'worker')) for x in command]
    require(manifest['label'] == receipt['label'] == JOB.name and manifest['command'] == command
        and launch['command'] == receipt['command'] == expanded, 'Exact actual label/argv')
    require(manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True
        and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [1]
        and manifest['cpu_threads'] == manifest['worker_threads'] == 1
        and manifest['max_ram_gib'] == 8 and manifest['timeout_seconds'] == 180
        and manifest['max_gpu_memory_mib'] == {'1': 4096}
        and manifest['environment'] == {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        'Exact isolated diagnostic resource/environment contract')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] == 0
        and receipt['timed_out'] is False and not receipt.get('resource_violation')
        and 0 < receipt['wall_seconds'] <= 180, 'Original receipt/cost/resource gate failed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == TARGET['UUID']
        and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        and len(launch['cores']) == 1, 'Actual GPU1/CPU1/deterministic environment')


def runtime_contract(runtime, op, launch, plan_digest):
    require(runtime['schema'] == 'sft31_consistent_probability_path_operation_v1'
        and runtime['plan_sha256'] == plan_digest and runtime['scope'] == op['scope'],
        'Actual worker schema/source scope')
    for key in ('source_sha256', 'fixture_sha256', 'reference_sha256'):
        require(runtime[key] == op[key], 'Actual immutable inventory differs: ' + key)
    require(runtime['training_calls'] == runtime['optimizer_calls'] == 0
        and all(runtime[k] is False for k in ('performance_comparison', 'complete_VJP_qualified',
            'quality_qualified', 'automatic_promotion')), 'Narrow operation-only scope')
    resources = runtime['resources']
    require(resources['CPU_affinity'] == launch['cores']
        and resources['Torch_threads'] == resources['Torch_interop_threads'] == 1
        and resources['GPU_capability'] == TARGET['GPU_capability']
        and resources['visible_UUID'] == TARGET['UUID']
        and resources['math_flags'] == {'allow_tf32': False,
            'allow_bf16_reduced_precision_reduction': False,
            'allow_fp16_reduced_precision_reduction': False}, 'Actual target/layout/math/thread guards')
    require(0 < runtime['wall_seconds'] <= 170 and 0 < resources['peak_RSS_bytes'] <= 8 * 2**30
        and 0 < resources['peak_allocated_GPU_bytes'] <= resources['peak_reserved_GPU_bytes'] <= 3.5 * 2**30,
        'Actual original worker resource/cost bounds')
    require(set(runtime['input_witness']) == {'Q', 'K', 'V', 'gO'}, 'All original inputs witnessed')
    for name, witness in runtime['input_witness'].items():
        layout = op['case']['actual_operand_layouts'][name]
        require(witness['shape'] == layout['shape'] and witness['stride'] == layout['stride']
            and witness['restored_bytes_exact'] is True
            and len(witness['represented_bytes_sha256']) == 64, 'Same represented BF16 input: ' + name)


def admission(path):
    require(Path(path).resolve() == CPU_ADMITTED, 'Exact root CPU admission path')
    plan, cpu_prep = read(path), read(CPU_PREP)
    require(plan['default_off'] is False and plan['dispatch_allowed'] is True
        and cpu_prep['default_off'] is True and cpu_prep['dispatch_allowed'] is False
        and set(plan) - set(cpu_prep) == {'root_source_admission'}, 'Exact root CPU admission additions')
    for key, value in cpu_prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'source_sha256', 'operation'):
            require(plan[key] == value, 'Prespecified CPU field differs: ' + key)
    require(plan['CPU_budget'] == CPU_BUDGET and cpu_prep['operation'] is None
        and all(plan['source_sha256'].get(k) == v for k, v in cpu_prep['source_sha256'].items()),
        'Frozen CPU resources/source policy')
    for name, digest in plan['source_sha256'].items():
        require(sha(name) == digest, 'Reader/policy source changed: ' + name)
    review = plan['root_source_admission']
    require(set(review) == {'path', 'sha256'} and sha(review['path']) == review['sha256'], 'Exact root CPU source review')
    binding = plan['operation']
    require(set(binding) == {'preparation', 'admitted_plan', 'manifest', 'job'}
        and binding['preparation'] == {'path': str(PREP), 'sha256': sha(PREP)}
        and binding['admitted_plan']['path'] == str(ADMITTED)
        and binding['manifest']['path'] == str(MANIFEST) and binding['job'] == str(JOB),
        'Exact prospective operation binding')
    for key in ('admitted_plan', 'manifest'):
        require(sha(binding[key]['path']) == binding[key]['sha256'], 'Root GPU binding changed: ' + key)
    prep, op, manifest = read(PREP), read(ADMITTED), read(MANIFEST)
    root_plan_contract(prep, op)
    require(op['arms'] == ARMS and op['keys'] == KEYS and op['coordinates'] == COORDINATES
        and op['target'] == TARGET and op['budget'] == BUDGET, 'Original selector/target/protocol')
    require(op['reference_admission']['sha256'] == sha(op['reference_admission']['path'])
        and op['baseline_localization_readout']['sha256'] == sha(op['baseline_localization_readout']['path']),
        'Prior reference/baseline admission changed')
    launch, receipt = read(JOB / 'launch.json'), read(JOB / 'receipt.json')
    require(read(JOB / 'job.json') == manifest
        and sha(JOB / 'job.json') == binding['manifest']['sha256'] == launch['job_sha256'], 'Actual manifest identity')
    manifest_contract(manifest, launch, receipt)
    expected = {**op['source_sha256'], **op['fixture_sha256'], **op['reference_sha256'],
        str(PREP): binding['preparation']['sha256'], str(ADMITTED): binding['admitted_plan']['sha256']}
    require(manifest['source_sha256'] == launch['source_sha256'] == expected, 'Exact actual source/input/reference closure')
    for digest in set(expected.values()):
        require(sha(JOB / 'sources' / digest) == digest, 'Actual archive digest differs')
    for name, digest in expected.items():
        require(sha(name) == digest, 'Actual current source/input/reference differs: ' + name)
    runtime = read(JOB / 'worker/probability-path.json')
    runtime_contract(runtime, op, launch, binding['admitted_plan']['sha256'])
    compiled = runtime['compiled']
    require(len(compiled) in (10, 20, 30), 'Exact bounded compiled-call inventory')
    for entry in compiled:
        require(entry['registers'] > 0 and not entry['PTX_atomic_instructions']
            and 'ptx' in entry['asm'] and 'cubin' in entry['asm'], 'Compiled resource/atomic contract')
        for item in entry['asm'].values():
            artifact = Path(item['path']).resolve()
            require(artifact.is_relative_to((JOB / 'worker').resolve()) and sha(artifact) == item['sha256']
                and artifact.stat().st_size == item['bytes'], 'Compiled artifact digest/path')
        if entry['kernel'] in (1, 2):
            require(entry['BF16_MMA_instructions'], 'Compiled QK/product BF16 MMA absent')
    return plan, op, runtime, receipt


def expected_shapes(hybrids):
    result = {}
    for arm in ARMS if hybrids else ARMS[:2]:
        for name, dtype, shape in (
            ('P_F32', 'F32', [8, 2047, 2047]),
            ('gV_shared_F32', 'F32', [4, 512]),
            ('gV_selected_BF16', 'BF16', [4, 512]),
            ('gV_per_head_F32', 'F32', [8, 4, 512]),
            ('gV_tile_partials_F32', 'F32', [8, 64, 4, 512]),
        ):
            result[arm + '_' + name] = (dtype, shape)
    for gang in range(2):
        for arm in ('control', 'tc'):
            result[f'{arm}_gang{gang}_scores_F32'] = ('F32', [4, 2047, 2047])
        for name in ('row_max', 'denominator', 'centered_delta'):
            result[f'gang{gang}_{name}_F32'] = ('F32', [4, 2047])
            if hybrids:
                result[f'controlScore_gang{gang}_{name}_F32'] = ('F32', [4, 2047])
    return result


def header_contract(entries, base, size, expected):
    require(set(entries) == set(expected), 'Exact proof tensor set')
    intervals = []
    for name, (dtype, shape) in expected.items():
        item = entries[name]; left, right = item['data_offsets']
        require(item['dtype'] == dtype and item['shape'] == shape
            and type(left) is type(right) is int and 0 <= left < right
            and right - left == math.prod(shape) * {'BF16': 2, 'F32': 4, 'F64': 8}[dtype],
            'Exact shape/dtype/byte interval: ' + name)
        intervals.append((left, right))
    intervals.sort()
    require(intervals[0][0] == 0 and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
        and base + intervals[-1][1] == size, 'Full proof interval/file coverage')


def array(path, name, expected=None):
    import numpy as np
    entries, base = header(path); item = entries[name]
    if expected is not None:
        require((item['dtype'], item['shape']) == expected, 'Referenced tensor header: ' + name)
    return np.memmap(path, mode='r', dtype={'BF16': '<u2', 'F32': '<f4', 'F64': '<f8'}[item['dtype']],
        offset=base + item['data_offsets'][0], shape=item['shape'])


def equal_bytes(a, b):
    import numpy as np
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = np.ascontiguousarray(a).view(np.uint8).reshape(-1), np.ascontiguousarray(b).view(np.uint8).reshape(-1)
    return all(bool(np.array_equal(a[i:i+2**20], b[i:i+2**20])) for i in range(0, a.size, 2**20))


def load_proof(runtime):
    import numpy as np
    info = runtime['proof']; path = Path(info['path']).resolve()
    require(path.is_relative_to((JOB / 'worker').resolve()) and sha(path) == info['sha256'], 'Actual proof digest/path')
    entries, base = header(path); expected = expected_shapes(runtime['hybrids_executed'])
    header_contract(entries, base, path.stat().st_size, expected)
    require(set(info['tensors']) == set(expected), 'Full payload metadata coverage')
    result = {}
    for name, (dtype, shape) in expected.items():
        x = np.memmap(path, mode='r', dtype='<u2' if dtype == 'BF16' else '<f4',
            offset=base + entries[name]['data_offsets'][0], shape=shape)
        require(info['tensors'][name] == {'shape': shape,
            'dtype': 'torch.bfloat16' if dtype == 'BF16' else 'torch.float32',
            'payload_sha256': hashlib.sha256(memoryview(x)).hexdigest()}, 'Actual tensor payload digest: ' + name)
        if '_scores_F32' in name:
            for row in range(2047):
                require(bool(np.isfinite(x[:, row, :row+1]).all()), 'Allowed full score nonfinite: ' + name)
        else:
            flat = x.reshape(-1)
            for first in range(0, x.size, 2**20):
                block = flat[first:first+2**20]
                require(not bool(np.any((block & 0x7f80) == 0x7f80)) if dtype == 'BF16'
                    else bool(np.isfinite(block).all()), 'Proof nonfinite: ' + name)
        result[name] = x
    return result


def independent_baselines(raw, op, runtime):
    import numpy as np
    old_path = op['baseline_localization_proof']['path']; rows = {}; gang_checks = []
    for gang, heads in enumerate(op['cohort']['reverse_head_gangs']):
        first = heads[0] - 8; checks = {}
        for arm in ('control', 'tc'):
            for field, expected in (
                ('P_F32', ('F32', [8, 2047, 2047])),
                ('gV_per_head_F32', ('F32', [8, 4, 512])),
                ('gV_tile_partials_F32', ('F32', [8, 64, 4, 512])),
            ):
                old = array(old_path, arm + '_' + field, expected)
                label = {'P_F32': 'P_full', 'gV_per_head_F32': 'gV_per_head_full512',
                    'gV_tile_partials_F32': 'tile_partials'}[field]
                checks[arm + '_' + label + '_exact'] = equal_bytes(raw[arm + '_' + field][first:first+4], old[first:first+4])
                del old
            old = array(old_path, arm + '_scores_selected_F32', ('F32', [8, 2047, 4]))
            checks[arm + '_selected_scores_exact'] = equal_bytes(raw[f'{arm}_gang{gang}_scores_F32'][:, :, KEYS], old[first:first+4])
            del old
        for name in ('row_max', 'denominator', 'centered_delta'):
            label = f'gang{gang}_{name}_F32'; old = array(old_path, label, ('F32', [4, 2047]))
            checks[name + '_exact'] = equal_bytes(raw[label], old); del old
        gang_checks.append({'gang': gang, 'heads': heads, 'checks': checks, 'passed': all(checks.values())})
    require(gang_checks == runtime['baseline_reproduction'], 'Independent baseline verdict differs from worker')
    for arm in ('control', 'tc'):
        a = array(old_path, arm + '_gV_shared_F32', ('F32', [4, 512]))
        b = array(old_path, arm + '_gV_selected_BF16', ('BF16', [4, 512]))
        rows[arm] = equal_bytes(raw[arm + '_gV_shared_F32'], a) and equal_bytes(raw[arm + '_gV_selected_BF16'], b)
        del a, b
    require(rows == runtime['final_baseline_BF16_rows_exact'], 'Independent baseline shared/represented BF16 differs')
    return {'gangs': gang_checks, 'shared_F32_and_BF16_rows': rows, 'passed': all(rows.values()) and all(x['passed'] for x in gang_checks)}


def reduction_checks(raw, arms):
    import numpy as np
    result = {}
    for arm in arms:
        head = raw[arm + '_gV_per_head_F32']; partials = raw[arm + '_gV_tile_partials_F32']
        accumulated = np.zeros_like(head)
        for tile in range(64):
            np.add(accumulated, partials[:, tile], out=accumulated)
        require(equal_bytes(accumulated, head), 'Original ascending query-tile F32 reduction differs: ' + arm)
        shared = np.zeros((4, 512), dtype=np.float32)
        for first in (4, 0):
            gang = np.zeros_like(shared)
            for h in range(first, first+4):
                np.add(gang, head[h], out=gang)
            np.add(shared, gang, out=shared)
        require(equal_bytes(shared, raw[arm + '_gV_shared_F32']), 'Original reverse-gang/head F32 reduction differs: ' + arm)
        bits = shared.view(np.uint32)
        rounded = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        require(equal_bytes(rounded, raw[arm + '_gV_selected_BF16']), 'Original F32-to-BF16 RNE boundary differs: ' + arm)
        result[arm] = {'ascending64_query_tile_F32_exact': True, 'reverse4head_gangs_F32_exact': True,
            'final_BF16_RNE_exact': True}
    return result


def normalized_row(values):
    """Tiny stdlib proof oracle only; actual chunked F64 reference below."""
    maximum = max(values); exponentials = [math.exp(x-maximum) for x in values]
    denominator = math.fsum(exponentials)
    return [x/denominator for x in exponentials]


def probability_metrics(raw):
    import numpy as np
    result = {}
    tokens = 2047; key_indices = np.arange(tokens)
    for source, arms in SAME_SCORE_PAIRS.items():
        prefix = 'control' if source == 'control_scores' else 'tc'
        accumulators = {arm: {'count': 0, 'absolute_sum': 0., 'squared_sum': 0., 'max': 0.,
            'max_coordinate': None, 'max_row_mass_error': 0., 'min_mass': 2., 'max_mass': 0.} for arm in arms}
        for gang, head_first in ((0, 4), (1, 0)):
            scores = raw[f'{prefix}_gang{gang}_scores_F32']
            for local_head in range(4):
                head = head_first + local_head
                for first in range(0, tokens, 32):
                    last = min(first+32, tokens); rows = np.arange(first, last)
                    allowed = key_indices[None, :] <= rows[:, None]
                    s = np.asarray(scores[local_head, first:last], dtype=np.float64)
                    s[~allowed] = -np.inf
                    weight = np.exp(s - np.max(s, axis=-1, keepdims=True))
                    reference = weight / np.sum(weight, axis=-1, dtype=np.float64, keepdims=True)
                    for arm in arms:
                        actual = np.asarray(raw[arm + '_P_F32'][head, first:last], dtype=np.float64)
                        require(bool(np.all(actual >= 0)) and bool(np.all(actual[~allowed] == 0)),
                            'Original causal/nonnegative P contract: ' + arm)
                        difference = np.abs(actual-reference); selected = difference[allowed]; a = accumulators[arm]
                        a['count'] += int(selected.size); a['absolute_sum'] += float(np.sum(selected, dtype=np.float64))
                        a['squared_sum'] += float(np.sum(selected**2, dtype=np.float64))
                        index = int(np.argmax(difference)); error = float(difference.reshape(-1)[index])
                        if error > a['max']:
                            row, key = np.unravel_index(index, difference.shape)
                            a['max'] = error; a['max_coordinate'] = {'query_head': head+8,
                                'query': first+int(row), 'key': int(key), 'reference': float(reference[row, key]),
                                'actual': float(actual[row, key])}
                        mass = np.sum(actual, axis=-1, dtype=np.float64)
                        a['max_row_mass_error'] = max(a['max_row_mass_error'], float(np.max(np.abs(mass-1))))
                        a['min_mass'] = min(a['min_mass'], float(np.min(mass)))
                        a['max_mass'] = max(a['max_mass'], float(np.max(mass)))
        result[source] = {'same_represented_F32_scores': True, 'reference': 'F64 causal softmax with fresh F64 denominator',
            'threshold_or_qualification_refit': False, 'diagnostic_only': True, 'arms': {}}
        for arm, a in accumulators.items():
            result[source]['arms'][arm] = {'allowed_elements': a['count'],
                'MAE': a['absolute_sum']/a['count'], 'RMS_error': math.sqrt(a['squared_sum']/a['count']),
                'maximum_absolute_error': a['max'], 'maximum_error_coordinate': a['max_coordinate'],
                'maximum_abs_row_sum_minus1': a['max_row_mass_error'], 'min_row_sum': a['min_mass'], 'max_row_sum': a['max_mass']}
    return result


def assess(path):
    import numpy as np
    plan, op, runtime, receipt = admission(path); raw = load_proof(runtime)
    for name in ('Q', 'K', 'V', 'gO'):
        operand = array(op['case']['arrays'], 'attention.' + name,
            ('BF16', op['case']['actual_operand_layouts'][name]['shape']))
        require(hashlib.sha256(memoryview(operand)).hexdigest()
            == runtime['input_witness'][name]['represented_bytes_sha256'],
            'Same original represented operand payload: ' + name)
        del operand
    baseline = independent_baselines(raw, op, runtime)
    result = {'schema': 'sft31_consistent_probability_path_readout_v1',
        'status': 'BASELINE_OR_SAME_SCORE_BRIDGE_FAILURE_RETAINED',
        'operation_admission': plan['operation'], 'GPU_receipt': receipt,
        'independent_baseline_reproduction': baseline,
        'same_score_bridge_reproduction': runtime['same_score_bridge_reproduction'],
        'original_fixed_failures_retained': True, 'original_policy': op['policy'],
        'gV_global_RMS_anchor': op['reference_global_RMS']['gV_reference64'],
        'keys': KEYS, 'coordinates': COORDINATES,
        'full_VJP_qualified': False, 'training_quality_qualified': False,
        'performance_comparison': False, 'automatic_promotion': False,
        'native_SDPA_instruction_identity_claimed': False,
        'four_fixed_rows_are_full_cohort_qualification': False}
    bridges = runtime['same_score_bridge_reproduction']
    expected_bridge_checks = {'probability', 'gV_selected', 'gV_tile_partials', 'row_max',
        'denominator', 'centered_delta', 'control_score_probability', 'control_score_gV_selected',
        'control_score_gV_tile_partials'}
    bridges_pass = len(bridges) == 2 and all(x['gang'] == i and set(x['checks']) == expected_bridge_checks
        and all(v is True for v in x['checks'].values()) and x['passed'] is True for i, x in enumerate(bridges))
    if not baseline['passed'] or not bridges_pass or not runtime['hybrids_executed']:
        require(runtime['status'] == 'BASELINE_OR_SAME_SCORE_BRIDGE_FAILURE_RETAINED', 'Worker failure scope differs')
        return result
    require(runtime['status'] == 'BASELINES_AND_SAME_SCORE_BRIDGES_PASS'
        and runtime['all_allowed_proofs_finite'] is True and len(runtime['compiled']) == 30,
        'Complete baseline/bridge/hybrid finite source gate')
    result['independent_original_reduction_checks'] = reduction_checks(raw, ARMS)
    from sft31_full_kv_readout_resume_20261008 import metrics
    from sft31_gv_localization_readout_resume_20261008 import value
    reference_tensor = array(op['case']['full_KV_reference'], 'gV_reference64', ('F64', [1, 4, 2047, 512]))
    reference = np.asarray(reference_tensor[0, 1, KEYS], dtype=np.float64)
    require(bool(np.isfinite(reference).all()), 'Same retained selected ideal FP64 reference finite')
    fixed = {}
    for arm in ARMS:
        report, _, _ = metrics(reference[None], value(raw[arm + '_gV_selected_BF16'])[None],
            op['reference_global_RMS']['gV_reference64'], op['policy'])
        for field in ('largest32_absolute_errors', 'largest32_error_rows'):
            for outlier in report[field]:
                outlier['key'] = KEYS[outlier['key']]; outlier['KV_head'] = 1
        report['all_KV_heads_keys_features_assessed'] = False
        report['assessed_original_keys'] = KEYS
        report['localization_only_not_full_original_cohort_qualification'] = True
        fixed[arm] = report
    go = array(op['case']['arrays'], 'attention.gO', ('BF16', [1, 2047, 32, 512]))
    require(hashlib.sha256(memoryview(go)).hexdigest() == runtime['input_witness']['gO']['represented_bytes_sha256'],
        'Original represented incoming gradient payload differs')
    scalar = []
    for key, feature in COORDINATES:
        slot = KEYS.index(key); gradient = value(go[0, key:, 8:16, feature]).T; arms = {}
        for arm in ARMS:
            p = np.asarray(raw[arm + '_P_F32'][:, key:, key], dtype=np.float64)
            terms = p * gradient; signed = math.fsum(terms.reshape(-1).tolist())
            absolute = math.fsum(np.abs(terms).reshape(-1).tolist())
            shared = float(raw[arm + '_gV_shared_F32'][slot, feature])
            represented = float(value(raw[arm + '_gV_selected_BF16'][slot:slot+1, feature:feature+1])[0, 0])
            arms[arm] = {'all_allowed_query_head_terms': int(terms.size),
                'F64_fsum_represented_P_times_BF16_gO': signed, 'sum_absolute_products': absolute,
                'cancellation_condition': absolute/abs(signed) if signed else None,
                'F32_shared_before_BF16': shared, 'actual_BF16': represented,
                'contraction_and_reduction_error_vs_same_P': shared-signed,
                'same_P_probability_error_vs_ideal_reference': signed-float(reference[slot, feature]),
                'final_error_vs_ideal_reference': represented-float(reference[slot, feature])}
        scalar.append({'KV_head': 1, 'key': key, 'feature': feature,
            'common_original_ideal_FP64_reference': float(reference[slot, feature]), 'arms': arms})
    result.update(status='CONSISTENT_SCORE_NORMALIZATION_LOCALIZATION_ASSESSED',
        fixed_reference_selected_row_metrics=fixed, same_score_probability_metrics=probability_metrics(raw),
        scalar_error_decomposition=scalar,
        interpretation='Paired P errors compare normalization at identical represented scores. Hybrid gV also retains its original product/reduction, so its ideal-reference error alone does not isolate normalization. No old M/L reuse, coordinate patch, changed tolerance or promotion.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"fixture_reads":0}')
        return
    began = time.monotonic()
    require(len(os.sched_getaffinity(0)) == 2 and os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'CPU-only two-core admission')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original CPU110s probability bound')))
    signal.alarm(110)
    result = assess(args.plan)
    result['CPU_resources'] = {'seconds': time.monotonic()-began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'framework_imports': 0}
    require(result['CPU_resources']['seconds'] <= 110 and result['CPU_resources']['peak_RSS_bytes'] <= 2*2**30,
        'Original CPU resource/cost bound')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')


if __name__ == '__main__':
    main()
