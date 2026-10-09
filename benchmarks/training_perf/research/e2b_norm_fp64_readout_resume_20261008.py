"""Default-off, stdlib-only prospective FP64 screen of saved RMSNorm outputs.

Native and candidate gates are independent. BF16 rounding floors are diagnostic;
they never change the fixed element/row budgets or the initial-cohort RMS.
"""
import argparse
import array
import hashlib
import heapq
import json
import math
import mmap
import os
from pathlib import Path
import resource
import struct
import sys
import threading
import time

from e2b_norm_capture_readout_resume_20261008 import fixture_bytes, unique_object
from e2b_native_norm_fp64_cpu_proof_resume_20261008 import reference, selected_rows
from e2b_compact_dyadic_floor_resume_20261008 import rne_dyadic
from e2b_pointer_profile_readout_v2_resume_20261008 import argument, read, require, sha

HERE = Path(__file__).resolve().parent
ARMS = ('native', 'candidate', 'ideal_BF16_floor')
OUTPUTS = ('Y', 'gX')


def decode(bits):
    return struct.unpack('<f', struct.pack('<I', bits << 16))[0]


def direct_bits(value):
    require(math.isfinite(value), 'FP64 reference is nonfinite')
    if value == 0:
        return 0x8000 if math.copysign(1., value) < 0 else 0
    numerator, denominator = value.as_integer_ratio()
    return rne_dyadic(numerator, -(denominator.bit_length() - 1))


def spacing(bits):
    exponent = (bits >> 7) & 255
    require(exponent != 255, 'Rounded BF16 reference is nonfinite')
    return math.ldexp(1., -133 if exponent == 0 else exponent - 134)


def rms(values):
    return math.sqrt(math.fsum(value * value for value in values) / len(values))


def ratio(numerator, denominator):
    # JSON has no infinity: preserve zero-reference failures explicitly.
    return numerator / denominator if denominator else (0. if numerator == 0 else None)


def quantiles(values):
    ordered = sorted(values)
    if not ordered:
        return {name: None for name in ('p50', 'p95', 'p99', 'max')}
    def at(fraction):
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])
    return {name: at(fraction) for name, fraction in (('p50', .5), ('p95', .95), ('p99', .99), ('max', 1.))}


class TensorFile:
    """Read only bounded tensor rows from a header-checked little-endian file."""
    def __init__(self, path, metadata):
        self.stream = Path(path).open('rb')
        prefix = self.stream.read(8)
        require(len(prefix) == 8, 'Incomplete tensor prefix')
        length = struct.unpack('<Q', prefix)[0]
        require(0 < length <= 1 << 20, 'Unbounded tensor header')
        raw = self.stream.read(length)
        self.header = json.loads(raw, object_pairs_hook=unique_object)
        self.base = 8 + length
        require(hashlib.sha256(raw).hexdigest() == metadata['header_sha256'], 'Tensor header binding differs')
        require(set(self.header) == set(metadata['tensors']), 'Tensor name binding differs')
        for name, observed in self.header.items():
            expected = metadata['tensors'][name]
            require(all(observed[key] == expected[key] for key in ('shape', 'dtype', 'data_offsets')), 'Tensor geometry binding differs')
        require(self.stream.seek(0, 2) == metadata['bytes'], 'Tensor file length differs')
        self.mapping = mmap.mmap(self.stream.fileno(), 0, access=mmap.ACCESS_READ)

    def bits(self, name, row=0, width=None):
        tensor = self.header[name]
        require(tensor['dtype'] == 'BF16', 'Only represented BF16 rows are admitted')
        width = tensor['shape'][-1] if width is None else width
        require(0 <= row < math.prod(tensor['shape']) // width, 'Tensor row out of range')
        begin = self.base + tensor['data_offsets'][0] + row * width * 2
        words = array.array('H')
        words.frombytes(self.mapping[begin:begin + width * 2])
        if sys.byteorder != 'little':
            words.byteswap()
        return words

    def payload(self, name):
        start, end = self.header[name]['data_offsets']
        return self.base + start, self.base + end

    def close(self):
        self.mapping.close()
        self.stream.close()


def keep(heap, score, index, extra=None, size=32):
    # Largest score, then ascending original coordinate on every tie.
    item = (score, -index, extra)
    if len(heap) < size:
        heapq.heappush(heap, item)
    elif item[:2] > heap[0][:2]:
        heapq.heapreplace(heap, item)


def ranked(heap):
    return sorted(heap, key=lambda item: (-item[0], -item[1]))


def full_disagreement(proof, output, shape, lookup):
    width, rows = shape[-1], math.prod(shape[:-1])
    coordinates, row_errors = [], []
    different, nonzero, squared = 0, 0, []
    for row in range(rows):
        native, candidate = proof.bits('native.' + output, row), proof.bits('candidate.' + output, row)
        local = []
        for feature, (left, right) in enumerate(zip(native, candidate)):
            different += left != right
            error = abs(lookup[left] - lookup[right])
            nonzero += error != 0
            local.append(error * error)
            if len(coordinates) < 32 or error > coordinates[0][0]:
                keep(coordinates, error, row * width + feature, (row, feature, left, right))
        row_error = math.sqrt(math.fsum(local) / width)
        squared.append(row_error * row_error)
        if len(row_errors) < 32 or row_error > row_errors[0][0]:
            keep(row_errors, row_error, row, row)
    coordinate_rows = [item[2][0] for item in ranked(coordinates)]
    rms_rows = [item[2] for item in ranked(row_errors)]
    chosen = sorted(set(coordinate_rows + rms_rows))
    require(len(chosen) <= 64, 'Supplementary row budget exceeded')
    return {'full_elements': rows * width, 'byte_different_elements': different,
        'numerically_different_elements': nonzero, 'full_disagreement_RMSE': math.sqrt(math.fsum(squared) / rows),
        'largest32_absolute_coordinates': [{'flattened_row': item[2][0], 'feature': item[2][1],
            'absolute_disagreement': item[0], 'native_bits': item[2][2], 'candidate_bits': item[2][3]}
            for item in ranked(coordinates)],
        'largest32_row_RMSE': [{'flattened_row': item[2], 'RMSE': item[0]} for item in ranked(row_errors)],
        'selected_union_rows': chosen}


def row_reference(fixture, case, row, output, lookup):
    name, width = case['module'], case['shape'][-1]
    x = [lookup[bits] for bits in fixture.bits(name + '.X', row)]
    incoming = [lookup[bits] for bits in fixture.bits(name + '.gY', row)]
    weight = [lookup[bits] for bits in fixture.bits(name + '.W', 0)] if case['with_scale'] else [1.] * width
    value, gradient = reference(x, weight, incoming, case['eps'])
    result = value if output == 'Y' else gradient
    require(all(math.isfinite(item) for item in result), 'Nonfinite analytic FP64 reference')
    return result


def identity(case, row, feature=None):
    heads = case['shape'][2] if len(case['shape']) == 4 else 1
    result = {'flattened_row': row, 'token': row // heads, 'head': row % heads}
    if feature is not None:
        result['feature'] = feature
    return result


def assess(case, output, cohort, rows, references, proof, initial_rms, lookup, violations, reference_proof):
    width = case['shape'][-1]
    state = {arm: {'errors': [], 'squared': [], 'reference_squared': [], 'element_violations': 0,
        'row_violations': 0, 'significant_errors': 0, 'top_elements': [], 'top_rows': [], 'row_ratios': [], 'zero_reference_error_rows': []}
        for arm in ARMS}
    for row in rows:
        reference64 = references[row]
        rounded = [direct_bits(value) for value in reference64]
        actual_bits = {arm: list(proof.bits(arm + '.' + output, row)) for arm in ('native', 'candidate')}
        actual_bits['ideal_BF16_floor'] = rounded
        row_rms = rms(reference64)
        reference_proof.write(json.dumps({'case': case['kind'], 'output': output, 'cohort': cohort,
            'row': row, 'reference64': reference64, 'RNE_BF16_bits': rounded,
            'native_bits': actual_bits['native'], 'candidate_bits': actual_bits['candidate']}, separators=(',', ':'), allow_nan=False) + '\n')
        for arm in ARMS:
            observed = state[arm]
            errors = []
            for feature, (value, bits, floor) in enumerate(zip(reference64, actual_bits[arm], rounded)):
                actual = lookup[bits]
                error = abs(actual - value)
                budget = 1.5 * spacing(floor) + 1e-6 * initial_rms
                failed = error > budget
                observed['element_violations'] += failed
                observed['significant_errors'] += error > 1e-6 * initial_rms
                errors.append(error)
                detail = {**identity(case, row, feature), 'reference64': value, 'actual_bits': bits,
                    'actual': actual, 'absolute_error': error, 'budget': budget,
                    'error_budget_ratio': ratio(error, budget)}
                keep(observed['top_elements'], error / budget, row * width + feature, detail)
                if failed:
                    violations.write(json.dumps({'case': case['kind'], 'output': output, 'cohort': cohort,
                        'arm': arm, 'gate': 'element', **detail}, separators=(',', ':'), allow_nan=False) + '\n')
            row_error = rms(errors)
            row_budget = .0045 * row_rms
            failed = row_error > row_budget
            observed['row_violations'] += failed
            observed['errors'].extend(errors)
            observed['squared'].append(math.fsum(error * error for error in errors))
            observed['reference_squared'].append(math.fsum(value * value for value in reference64))
            if row_rms:
                observed['row_ratios'].append(row_error / row_rms)
            elif row_error == 0:
                observed['row_ratios'].append(0.)
            detail = {**identity(case, row), 'reference_RMS': row_rms, 'RMSE': row_error,
                'budget': row_budget, 'RMSE_over_reference_RMS': ratio(row_error, row_rms),
                'zero_reference_nonzero_error': row_rms == 0 and row_error != 0}
            keep(observed['top_rows'], row_error / row_budget if row_budget else (math.inf if row_error else 0), row, detail)
            if detail['zero_reference_nonzero_error']:
                observed['zero_reference_error_rows'].append(identity(case, row))
            if failed:
                violations.write(json.dumps({'case': case['kind'], 'output': output, 'cohort': cohort,
                    'arm': arm, 'gate': 'row', **detail}, separators=(',', ':'), allow_nan=False) + '\n')
    result = {}
    for arm, observed in state.items():
        error_squared, reference_squared = math.fsum(observed['squared']), math.fsum(observed['reference_squared'])
        result[arm] = {'assessed_rows': len(rows), 'assessed_elements': len(rows) * width,
            'finite': True, 'element_violations': observed['element_violations'], 'row_violations': observed['row_violations'],
            'significant_error_count': observed['significant_errors'], 'significant_error_threshold': 1e-6 * initial_rms,
            'absolute_error': quantiles(observed['errors']), 'relative_L2': ratio(math.sqrt(error_squared), math.sqrt(reference_squared)),
            'assessed_reference_RMS': math.sqrt(reference_squared / (len(rows) * width)) if rows else None,
            'row_RMSE_over_reference_RMS_distribution': quantiles(observed['row_ratios']),
            'zero_reference_nonzero_error_rows': observed['zero_reference_error_rows'],
            'largest32_error_budget_coordinates': [item[2] for item in ranked(observed['top_elements'])],
            'largest32_row_budget_ratios': [item[2] for item in ranked(observed['top_rows'])],
            'qualified': observed['element_violations'] == observed['row_violations'] == 0}
    return {'rows': rows, 'fixed_initial_reference_RMS': initial_rms, 'arms': result}


def admitted(job_path, prespec):
    job_path = Path(job_path).resolve()
    require(prespec['reader_sha256'] == sha(__file__), 'CPU reader differs from prespecification')
    for path, digest in prespec['source_sha256'].items():
        require(sha(path) == digest, 'Pinned numerical/helper source differs: ' + path)
    policy = read(prespec['policy'])
    require(sha(prespec['policy']) == prespec['policy_sha256'], 'Original numerical policy differs')
    capture = read(prespec['capture_admission'])
    require(sha(prespec['capture_admission']) == prespec['capture_admission_sha256']
        and capture['schema'] == 'e2b_actual_norm_capture_readout_v1'
        and capture['status'] == 'NATIVE_NORM_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
        and capture['captured_rank'] == 2 and capture['captured_update'] == 1
        and all(item['warmup_and_update1_exact'] for item in capture['same_implementation_repeatability'])
        and [item['rank'] for item in capture['same_implementation_repeatability']] == list(range(6)), 'Capture lacks exact source/trajectory admission')
    for path, digest in capture['evidence_sha256'].items():
        require(sha(path) == digest, 'Admitted capture evidence differs')
    fixture_path = Path(capture['capture']) / 'worker/rank2.norm-cases.safetensors'
    require(sha(fixture_path) == capture['fixture']['file_sha256'] == prespec['fixture_sha256'], 'Represented common operands differ')
    job, launch, receipt = [read(job_path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(job_path / 'job.json') == launch['job_sha256']
        and job['source_sha256'] == launch['source_sha256'], 'Operation archive/launch binding differs')
    command = job['command']
    plan_path = argument(command, 'plan')
    require(plan_path in prespec['operation_plan_paths'], 'Operation plan is outside prospective target set')
    plan_digest = job['source_sha256'][plan_path]
    plan = read(job_path / 'sources' / plan_digest)
    preparation_path = prespec['operation_plan_paths'][plan_path]
    preparation = read(preparation_path)
    require(sha(preparation_path) == prespec['source_sha256'][preparation_path], 'Operation preparation differs')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'source_sha256'):
            require(plan[key] == value, 'Frozen operation contract differs: ' + key)
    require(plan['dispatch_admitted'] is True and plan['schema'] == 'e2b_native_fused_norm_operation_plan_v1'
        and all(plan['source_sha256'].get(path) == digest for path, digest in preparation['source_sha256'].items()), 'Operation was unadmitted or source closure differs')
    require(job['source_sha256'] == dict(plan['source_sha256'], **{plan_path: plan_digest}), 'Queue source closure differs')
    for path, digest in job['source_sha256'].items():
        require(sha(job_path / 'sources' / digest) == digest, 'Archived operation source differs')
    worker = str(HERE / 'e2b_norm_operation_resume_20261008.py')
    require(command.count(worker) == command.count('--run') == 1
        and argument(command, 'output') == '{output}', 'Operation command differs')
    actual_command = [item.replace('{output}', str(job_path / 'worker')) for item in command]
    require(actual_command == launch['command'] == receipt['command'], 'Operation actual argv differs')
    physical = plan['resources']['physical_GPU']
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == [physical]
        and launch['uuids'] == [plan['uuid']], 'Actual board identity differs')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 120
        and job['timeout_seconds'] == 120 and job['cpu_threads'] == 2 and job['max_ram_gib'] == 4
        and job['max_gpu_memory_mib'] == {str(physical): 4096}, 'Operation completion/resource gate failed')
    require(plan['policy_sha256'] == prespec['policy_sha256']
        and plan['prospective_accuracy_policy'] == policy['prospective_accuracy_policy']
        and plan['capture_admission_sha256'] == prespec['capture_admission_sha256']
        and plan['fixture_sha256'] == prespec['fixture_sha256']
        and plan['supplementary_cohorts'] == prespec['supplementary_cohorts'], 'Common numerical/fixture contract differs')
    worker_dir = job_path / 'worker'
    require(read(worker_dir / 'executed-plan.json') == plan, 'Executed operation plan differs')
    for path, digest in plan['source_sha256'].items():
        require(sha(worker_dir / 'sources' / digest) == digest, 'Executed source snapshot differs')
    result, runtime = read(worker_dir / 'norm-operation.json'), read(worker_dir / 'norm-operation-runtime.json')
    require(result['schema'] == 'e2b_native_fused_norm_operation_v1'
        and result['status'] == 'OPERATION_OUTPUTS_EXPORTED_NO_ACCURACY_VERDICT'
        and result['plan_sha256'] == runtime['plan_sha256'] == plan_digest
        and result['worker_sha256'] == runtime['worker_sha256'] == plan['worker_sha256']
        and result['fixture_sha256'] == runtime['fixture_sha256'] == prespec['fixture_sha256']
        and result['capture_admission_sha256'] == runtime['capture_admission_sha256'] == prespec['capture_admission_sha256']
        and result['runtime']['path'] == str(worker_dir / 'norm-operation-runtime.json')
        and result['runtime']['sha256'] == sha(worker_dir / 'norm-operation-runtime.json'), 'Operation result/runtime binding differs')
    require(runtime['schema'] == 'e2b_native_fused_norm_runtime_v1' and runtime['completed'] is True
        and runtime['source_sha256'] == plan['source_sha256'] and runtime['visible_UUID'] == plan['uuid']
        and runtime['physical_GPU'] == physical and runtime['GPU_capability'] == plan['GPU_capability'] and runtime['logical_device'] == 0
        and plan['CPU_affinity_mode'] == 'inherit_queue_exact_two'
        and runtime['CPU_affinity'] == launch['cores'] and len(launch['cores']) == len(set(launch['cores'])) == 2
        and runtime['torch_threads'] == 2
        and runtime['torch_version'] == plan['native_versions']['torch']
        and runtime['cases_completed'] == 4 and 0 < runtime['wall_seconds'] <= 110
        and runtime['peak_RSS_bytes'] <= 4 * 1024**3
        and max(runtime['peak_allocated_GPU_bytes'], runtime['peak_reserved_GPU_bytes']) <= 3 * 1024**3
        and all(runtime[key] == 0 for key in ('full_model_loads', 'optimizer_calls', 'training_calls', 'performance_timing_calls', 'kernel_integrations'))
        and runtime['automatic_promotion'] is False, 'Operation runtime/resource/scope witness differs')
    require(result['policy_sha256'] == prespec['policy_sha256'] and result['supplementary_cohorts'] == prespec['supplementary_cohorts']
        and result['native_and_candidate_accuracy'] == 'UNMEASURED' and result['performance_evidence'] is False
        and result['training_quality_evidence'] is False and result['automatic_promotion'] is False
        and len(result['cases']) == len(capture['cases']) == len(plan['cases']) == 4, 'Worker exceeds output-only scope')
    for relative, spec in runtime['JIT_artifacts'].items():
        artifact = (worker_dir / relative).resolve()
        require(artifact.is_relative_to(worker_dir.resolve()) and artifact.stat().st_size == spec['bytes']
            and sha(artifact) == spec['sha256'], 'Retained JIT artifact binding differs')
    return policy, capture, fixture_path, plan, result, runtime, receipt


def analyze(job_path, prespec, output):
    policy, capture, fixture_path, plan, exported, runtime, receipt = admitted(job_path, prespec)
    lookup = [decode(bits) for bits in range(65536)]
    fixture = TensorFile(fixture_path, capture['fixture'])
    violations_path = output.with_suffix('.violations.jsonl')
    reference_path = output.with_suffix('.references.jsonl')
    reports, totals = [], {output: 0 for output in OUTPUTS}
    with violations_path.open('x') as violations, reference_path.open('x') as reference_proof:
        try:
            for observed, captured, template in zip(exported['cases'], capture['cases'], plan['cases']):
                shape, module = captured['shape'], captured['module']
                width, heads = shape[-1], shape[2] if len(shape) == 4 else 1
                require(observed['module'] == module == template['module'] and observed['kind'] == template['kind']
                    and observed['shape'] == shape and observed['eps'] == captured['eps'] == 1e-6
                    and observed['with_scale'] is captured['with_scale'] and observed['actual_weight_requires_grad'] is False
                    and observed['source_tensor_metadata'] == captured['tensors']
                    and observed['restored_X_stride'] == captured['stride'] and observed['restored_gY_stride'] == captured['incoming_stride'], 'Restored common module contract differs')
                for suffix, digest in observed['GPU_operand_payload_sha256'].items():
                    require(digest == captured['tensors'][module + '.' + suffix]['payload_sha256'], 'GPU operand bytes differ')
                require(set(observed['GPU_operand_payload_sha256']) == ({'X', 'gY', 'W'} if captured['with_scale'] else {'X', 'gY'})
                    and set(observed['candidate_packing']) == {'X', 'gY'}
                    and all(item['represented_bytes_exact'] is True for item in observed['candidate_packing'].values()), 'Candidate represented input boundary differs')
                for suffix, item in observed['candidate_packing'].items():
                    original_stride = captured['stride' if suffix == 'X' else 'incoming_stride']
                    require(item['original_stride'] == original_stride and type(item['materialized']) is bool
                        and len(item['candidate_stride']) == len(shape)
                        and all(type(step) is int and step >= 0 and (size == 1 or step == math.prod(shape[index + 1:]))
                            for index, (size, step) in enumerate(zip(shape, item['candidate_stride']))), 'Candidate logical packing layout differs')
                expected = {arm + '.' + name: (shape, {'BF16'}) for arm in ('native', 'candidate') for name in OUTPUTS}
                expected.update({name: ([math.prod(shape[:-1])], {'F32'}) for name in ('candidate.Mean', 'candidate.Rstd')})
                proof_path = Path(job_path).resolve() / 'worker' / (observed['kind'] + '.norm-operation.safetensors')
                require(observed['proof']['path'] == str(proof_path), 'Proof output escaped selected job')
                metadata = fixture_bytes(proof_path, expected)
                require(metadata['file_sha256'] == observed['proof']['sha256'] and observed['all_outputs_finite'] is True
                    and set(observed['proof']['tensors']) == set(observed['finite']) == set(expected)
                    and all(observed['finite'].get(name) is True for name in expected), 'Full output bytes/finite gate differs')
                for name, tensor in metadata['tensors'].items():
                    recorded = observed['proof']['tensors'][name]
                    require(all(tensor[key] == recorded[key] for key in ('shape', 'dtype', 'payload_sha256', 'finite')), 'Per-output proof binding differs')
                proof = TensorFile(proof_path, metadata)
                try:
                    a, b = proof.payload('native.Y'), fixture.payload(module + '.Y')
                    require(a[1] - a[0] == b[1] - b[0], 'Native/capture forward sizes differ')
                    exact = all(proof.mapping[left:left + min(1 << 20, a[1] - left)]
                        == fixture.mapping[b[0] + left - a[0]:b[0] + left - a[0] + min(1 << 20, a[1] - left)]
                        for left in range(a[0], a[1], 1 << 20))
                    require(exact is observed['native_Y_equals_full_captured_Y_bytes'], 'Full native replay diagnostic differs')
                    case = {'module': module, 'kind': observed['kind'], 'shape': shape, 'with_scale': captured['with_scale'], 'eps': captured['eps']}
                    initial_rows = selected_rows(policy['FP64_reference']['row_selection']['hash_seed'], module, shape[1], heads)
                    require(len(initial_rows) <= 32 + 4 * heads, 'Initial selection budget exceeded')
                    case_report = {**case, 'proof': metadata, 'proof_path': str(proof_path), 'native_Y_equals_full_captured_Y_bytes': exact,
                        'restored_X_stride': observed['restored_X_stride'], 'restored_gY_stride': observed['restored_gY_stride'],
                        'candidate_packing': observed['candidate_packing'], 'outputs': {}}
                    for output_name in OUTPUTS:
                        initial = {row: row_reference(fixture, case, row, output_name, lookup) for row in initial_rows}
                        initial_rms = rms([value for row in initial_rows for value in initial[row]])
                        initial_report = assess(case, output_name, 'initial', initial_rows, initial, proof, initial_rms, lookup, violations, reference_proof)
                        disagreement = full_disagreement(proof, output_name, shape, lookup)
                        supplementary = sorted(set(disagreement['selected_union_rows']) - set(initial_rows))
                        require(len(supplementary) <= 64 and len(initial_rows) + len(supplementary) <= 128, 'FP64 row budget exceeded')
                        refs = {row: row_reference(fixture, case, row, output_name, lookup) for row in supplementary}
                        supplemental_report = assess(case, output_name, 'supplementary_new_rows', supplementary, refs, proof, initial_rms, lookup, violations, reference_proof)
                        totals[output_name] += (len(initial_rows) + len(supplementary)) * width
                        require(totals[output_name] <= 277504, 'Assessed element budget exceeded')
                        case_report['outputs'][output_name] = {'initial': initial_report, 'supplementary': supplemental_report,
                            'whole_output_disagreement': disagreement,
                            'native_qualified': all(report['arms']['native']['qualified'] for report in (initial_report, supplemental_report)),
                            'candidate_qualified': all(report['arms']['candidate']['qualified'] for report in (initial_report, supplemental_report))}
                        reference_proof.flush(); violations.flush()
                        require(reference_path.stat().st_size + violations_path.stat().st_size <= .25 * 1024**3, 'Retained proof disk budget exceeded')
                    reports.append(case_report)
                finally:
                    proof.close()
        finally:
            fixture.close()
    native_pass = all(item['outputs'][output_name]['native_qualified'] for item in reports for output_name in OUTPUTS)
    candidate_pass = all(item['outputs'][output_name]['candidate_qualified'] for item in reports for output_name in OUTPUTS)
    return {'schema': 'e2b_norm_fp64_accuracy_readout_v1', 'status': 'SCOPED_NUMERICAL_PASS' if native_pass and candidate_pass else 'SCOPED_NUMERICAL_GATE_FAILURE',
        'job': str(Path(job_path).resolve()), 'GPU_physical_id': plan['resources']['physical_GPU'], 'GPU_UUID': plan['uuid'], 'GPU_capability': runtime['GPU_capability'],
        'candidate_kernel_sha256': plan['source_sha256'][plan['candidate']], 'capture_admission_sha256': prespec['capture_admission_sha256'],
        'fixture_sha256': prespec['fixture_sha256'], 'policy_sha256': prespec['policy_sha256'],
        'native_qualified': native_pass, 'candidate_qualified': candidate_pass,
        'both_arms_all_initial_and_supplementary_gates_pass': native_pass and candidate_pass,
        'eligible_for_component_timing': native_pass and candidate_pass, 'automatic_promotion': False,
        'performance_evidence': False, 'training_quality_evidence': False, 'hardware_limit_claim': False,
        'cases': reports, 'assessed_elements_per_output': totals,
        'prospective_accuracy_policy': policy['prospective_accuracy_policy'], 'row_selection': policy['FP64_reference']['row_selection'],
        'all_violations': {'path': str(violations_path), 'sha256': sha(violations_path), 'bytes': violations_path.stat().st_size},
        'selected_reference_and_native_candidate_proof': {'path': str(reference_path), 'sha256': sha(reference_path), 'bytes': reference_path.stat().st_size},
        'operation_wall_seconds': receipt['wall_seconds'],
        'evidence_sha256': {str(path): sha(path) for path in (Path(__file__), Path(job_path) / 'job.json', Path(job_path) / 'launch.json', Path(job_path) / 'receipt.json',
            Path(job_path) / 'worker/norm-operation.json', Path(job_path) / 'worker/norm-operation-runtime.json')},
        'limits': ['Sampled-row higher-precision analytic reference; no full-array FP64 or exact real-arithmetic claim.',
            'Native and candidate gates stay separate; ideal BF16 floor never relaxes either gate.',
            'Fixed initial-cohort RMS and original initial verdict retained for each output/case; all new disagreement rows also required.',
            'Local norm input VJP only; frozen W, no dW, residual-use gradient, DDP, optimizer, training, or quality test.',
            'Qualification applies only to this board/architecture and represented fixture; another architecture requires its own screen.',
            'Original storage offsets/pointer alignment were not captured; replay restores logical strides and represented values.',
            'Captured incoming gradients belong to selected pointer with dense backward; combined compact incoming identity is unmeasured.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0, 'tensor_payload_reads': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.job and args.output and not args.output.exists(), 'Declare fresh result, prospective plan and selected operation job')
    prespec = read(args.plan)
    require(prespec['dispatch_admitted'] is True, 'CPU numerical screen is not admitted')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {44, 45})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    result = analyze(args.job, prespec, args.output)
    stop.set(); watcher.join(timeout=1)
    require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Tensor framework entered stdlib reader')
    result['reader_plan_sha256'] = sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RAM_cap_GiB': 2, 'worker_timeout_seconds': 110, 'Torch_imports': 0, 'GPU_calls': 0, 'models_loaded': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    require(args.output.stat().st_size + sum(result[key]['bytes'] for key in
        ('all_violations', 'selected_reference_and_native_candidate_proof')) <= .25 * 1024**3,
        'Complete numerical result exceeds retained disk budget')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'native_qualified': result['native_qualified'],
        'candidate_qualified': result['candidate_qualified'], 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
