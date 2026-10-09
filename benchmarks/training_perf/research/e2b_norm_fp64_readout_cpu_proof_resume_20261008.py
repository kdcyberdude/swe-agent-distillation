"""Bounded stdlib synthetic proof; no actual norm fixtures or output errors."""
import argparse
import copy
import io
import json
import math
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

import e2b_norm_fp64_readout_resume_20261008 as reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [44, 45]
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    lookup = [reader.decode(bits) for bits in range(65536)]
    check('positive_zero', reader.direct_bits(0.) == 0)
    check('negative_zero', reader.direct_bits(-0.) == 0x8000)
    check('nearest_even_halfway_even', reader.direct_bits(1. + 2.**-8) == 0x3f80)
    check('nearest_even_halfway_odd', reader.direct_bits(1. + 3 * 2.**-8) == 0x3f82)
    check('negative_halfway_even', reader.direct_bits(-(1. + 2.**-8)) == 0xbf80)
    direct = 1. + 2.**-8 + 2.**-40
    intermediate = struct.unpack('<f', struct.pack('<f', direct))[0]
    check('direct_binary64_avoids_FP32_double_rounding', reader.direct_bits(direct) == 0x3f81
          and reader.direct_bits(intermediate) == 0x3f80)
    check('subnormal_halfway_rounds_even_zero', reader.direct_bits(2.**-134) == 0)
    check('subnormal_odd_halfway_rounds_even_two', reader.direct_bits(3 * 2.**-134) == 2)
    check('negative_subnormal_halfway_retains_zero_sign', reader.direct_bits(-2.**-134) == 0x8000)
    check('binade_carry_rounds_two', reader.direct_bits(2. - 2.**-8) == 0x4000)
    check('zero_and_subnormal_spacing', reader.spacing(0) == reader.spacing(1) == 2.**-133)
    check('minimum_normal_spacing', reader.spacing(0x80) == 2.**-133)
    check('rounded_binade_spacing', reader.spacing(0x3f80) == 2.**-7 and reader.spacing(0x4000) == 2.**-6)
    try:
        reader.direct_bits(float('nan'))
    except ValueError:
        check('nonfinite_reference_rejected', True)
    else:
        raise AssertionError('Nonfinite reference admitted')
    for tokens, heads in ((3, 1), (3, 8), (8192, 1), (8192, 8)):
        chosen = reader.selected_rows('sealed_seed', 'sealed.module', tokens, heads)
        check(f'selection_deterministic_T{tokens}_H{heads}', chosen == reader.selected_rows('sealed_seed', 'sealed.module', tokens, heads))
        check(f'selection_bounds_T{tokens}_H{heads}', len(chosen) <= min(tokens * heads, 32 + 4 * heads)
              and all(0 <= row < tokens * heads for row in chosen)
              and all(token * heads + head in chosen for token in (0, tokens - 1) for head in range(heads)))
    class FakeProof:
        def __init__(self, native, candidate):
            self.arrays = {'native.Y': native, 'candidate.Y': candidate}
        def bits(self, name, row):
            return self.arrays[name][row]
    case = {'module': 'toy.norm', 'kind': 'toy', 'shape': [1, 2, 4], 'eps': 1e-6, 'with_scale': False}
    refs = {0: [0., 1., 1., 1.]}
    proof = FakeProof([[reader.direct_bits(2.**-20), 0x3f80, 0x3f80, 0x3f80]], [[0, 0x3f80, 0x3f80, 0x3f80]])
    violation, proof_stream = io.StringIO(), io.StringIO()
    metrics = reader.assess(case, 'Y', 'initial', [0], refs, proof, math.sqrt(.75), lookup, violation, proof_stream)
    check('native_nearzero_strict_failure_preserved', metrics['arms']['native']['element_violations'] == 1
          and not metrics['arms']['native']['qualified'])
    check('candidate_independent_pass', metrics['arms']['candidate']['qualified'])
    check('floor_cannot_repair_native', metrics['arms']['ideal_BF16_floor']['qualified']
          and not metrics['arms']['native']['qualified'])
    check('all_element_violations_retained', len(violation.getvalue().splitlines()) == 1
          and json.loads(violation.getvalue())['feature'] == 0)
    check('selected_reference_and_both_arm_bits_retained', json.loads(proof_stream.getvalue())['native_bits'][0] == reader.direct_bits(2.**-20))
    zero = {0: [0.] * 4}
    zero_proof = FakeProof([[1, 0, 0, 0]], [[0] * 4])
    m = reader.assess(case, 'Y', 'initial', [0], zero, zero_proof, 0., lookup, io.StringIO(), io.StringIO())
    check('zero_row_no_additive_floor', m['arms']['native']['element_violations'] == 0
          and m['arms']['native']['row_violations'] == 1 and m['arms']['native']['relative_L2'] is None)
    tiny = {0: [2.**-134] * 4}
    m = reader.assess(case, 'Y', 'initial', [0], tiny, FakeProof([[0] * 4], [[0] * 4]), 2.**-134,
                      lookup, io.StringIO(), io.StringIO())
    check('floor_row_failure_diagnostic_preserved', not m['arms']['ideal_BF16_floor']['qualified'])
    supplemental = reader.assess(case, 'Y', 'supplementary_new_rows', [0], refs, proof, math.sqrt(.75),
                                 lookup, io.StringIO(), io.StringIO())
    check('supplement_keeps_initial_global_RMS', supplemental['fixed_initial_reference_RMS'] == metrics['fixed_initial_reference_RMS'])
    check('empty_supplement_is_explicit_zero_coverage', reader.assess(case, 'Y', 'supplementary_new_rows', [], {}, proof,
          math.sqrt(.75), lookup, io.StringIO(), io.StringIO())['arms']['native']['assessed_elements'] == 0)
    left, right = [[0x3f80] * 4 for _ in range(40)], [[0x3f80] * 4 for _ in range(40)]
    right[35][3] = 0x3f90
    disagreement = reader.full_disagreement(FakeProof(left, right), 'Y', [1, 40, 4], lookup)
    check('whole_output_largest_coordinate_identified', disagreement['largest32_absolute_coordinates'][0]['flattened_row'] == 35
          and disagreement['largest32_absolute_coordinates'][0]['feature'] == 3)
    check('whole_output_zero_ties_stable_ascending', [item['flattened_row'] * 4 + item['feature'] for item in disagreement['largest32_absolute_coordinates'][1:]] == list(range(31)))
    check('supplementary_union_at_most64', len(disagreement['selected_union_rows']) <= 64)
    check('byte_and_numerical_disagreements_distinct', reader.full_disagreement(FakeProof([[0] * 4], [[0x8000] * 4]),
          'Y', [1, 1, 4], lookup)['numerically_different_elements'] == 0)
    check('exact_linear_quantile_arithmetic', reader.quantiles([0., 1., 2., 3.])['p50'] == 1.5
          and reader.quantiles([0., 1., 2., 3.])['p95'] == 2.8499999999999996)
    # Tiny in-memory archive/result schemas exercise admission without reading
    # actual jobs, fixtures, worker outputs, or any framework.
    job_path = Path('/synthetic/norm-job')
    plan_path, prep_path = '/synthetic/admitted.json', '/synthetic/preparation.json'
    policy_path, capture_path = '/synthetic/policy.json', '/synthetic/capture-readout.json'
    fixture_path = '/synthetic/capture/worker/rank2.norm-cases.safetensors'
    worker = str(reader.HERE / 'e2b_norm_operation_resume_20261008.py')
    candidate = '/synthetic/fused-kernel.py'
    sha_values = {str(Path(reader.__file__)): 'a' * 64, policy_path: 'b' * 64, capture_path: 'c' * 64,
        fixture_path: 'd' * 64, worker: 'e' * 64, plan_path: 'f' * 64, prep_path: 'g' * 64,
        str(job_path / 'job.json'): 'h' * 64, str(job_path / 'worker/norm-operation-runtime.json'): 'i' * 64,
        candidate: 'j' * 64}
    numerical_policy = {'strict': 'fixed'}
    supp = {'fixed_initial_RMS': True}
    sources = {worker: 'e' * 64, candidate: 'j' * 64}
    op_plan = {'schema': 'e2b_native_fused_norm_operation_plan_v1', 'dispatch_admitted': True,
        'source_sha256': sources, 'resources': {'physical_GPU': 2}, 'uuid': 'synthetic-UUID',
        'policy_sha256': 'b' * 64, 'prospective_accuracy_policy': numerical_policy,
        'capture_admission_sha256': 'c' * 64, 'fixture_sha256': 'd' * 64,
        'supplementary_cohorts': supp, 'worker_sha256': 'e' * 64, 'GPU_capability': [8, 9],
        'CPU_affinity_mode': 'inherit_queue_exact_two', 'native_versions': {'torch': 'toy-version'}, 'cases': [{}, {}, {}, {}]}
    preparation = {**op_plan, 'dispatch_admitted': False}
    command = ['python', worker, '--run', '--plan', plan_path, '--output', '{output}']
    actual_command = [item.replace('{output}', str(job_path / 'worker')) for item in command]
    archive_sources = {**sources, plan_path: 'f' * 64}
    job = {'source_sha256': archive_sources, 'command': command, 'gpus': [2], 'timeout_seconds': 120,
        'cpu_threads': 2, 'max_ram_gib': 4, 'max_gpu_memory_mib': {'2': 4096}}
    launch = {'job_sha256': 'h' * 64, 'source_sha256': archive_sources, 'command': actual_command,
        'gpus': [2], 'uuids': ['synthetic-UUID'], 'cores': [0, 1]}
    receipt = {'command': actual_command, 'gpus': [2], 'exit_code': 0, 'reason': 'completed',
        'timed_out': False, 'wall_seconds': 1.}
    captured = {'schema': 'e2b_actual_norm_capture_readout_v1', 'status': 'NATIVE_NORM_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED', 'captured_rank': 2,
        'captured_update': 1, 'same_implementation_repeatability': [{'rank': rank, 'warmup_and_update1_exact': True} for rank in range(6)],
        'evidence_sha256': {}, 'capture': '/synthetic/capture', 'fixture': {'file_sha256': 'd' * 64}, 'cases': [{}, {}, {}, {}]}
    runtime = {'schema': 'e2b_native_fused_norm_runtime_v1', 'completed': True, 'source_sha256': sources,
        'visible_UUID': 'synthetic-UUID', 'physical_GPU': 2, 'GPU_capability': [8, 9], 'logical_device': 0,
        'CPU_affinity': [0, 1], 'torch_threads': 2, 'torch_version': 'toy-version', 'cases_completed': 4, 'wall_seconds': 1.,
        'peak_RSS_bytes': 1024, 'peak_allocated_GPU_bytes': 1024, 'peak_reserved_GPU_bytes': 1024,
        'full_model_loads': 0, 'optimizer_calls': 0, 'training_calls': 0, 'performance_timing_calls': 0,
        'kernel_integrations': 0, 'automatic_promotion': False, 'JIT_artifacts': {}, 'plan_sha256': 'f' * 64,
        'worker_sha256': 'e' * 64, 'capture_admission_sha256': 'c' * 64, 'fixture_sha256': 'd' * 64}
    exported = {'schema': 'e2b_native_fused_norm_operation_v1', 'status': 'OPERATION_OUTPUTS_EXPORTED_NO_ACCURACY_VERDICT',
        'plan_sha256': 'f' * 64, 'worker_sha256': 'e' * 64, 'fixture_sha256': 'd' * 64,
        'capture_admission_sha256': 'c' * 64, 'runtime': {'path': str(job_path / 'worker/norm-operation-runtime.json'), 'sha256': 'i' * 64},
        'policy_sha256': 'b' * 64, 'supplementary_cohorts': supp, 'native_and_candidate_accuracy': 'UNMEASURED',
        'performance_evidence': False, 'training_quality_evidence': False, 'automatic_promotion': False, 'cases': [{}, {}, {}, {}]}
    prespec = {'reader_sha256': 'a' * 64, 'source_sha256': {prep_path: 'g' * 64}, 'policy': policy_path,
        'policy_sha256': 'b' * 64, 'capture_admission': capture_path, 'capture_admission_sha256': 'c' * 64,
        'fixture_sha256': 'd' * 64, 'operation_plan_paths': {plan_path: prep_path}, 'supplementary_cohorts': supp}
    mapping = {policy_path: {'prospective_accuracy_policy': numerical_policy}, capture_path: captured,
        str(job_path / 'job.json'): job, str(job_path / 'launch.json'): launch, str(job_path / 'receipt.json'): receipt,
        str(job_path / 'sources' / ('f' * 64)): op_plan, prep_path: preparation,
        str(job_path / 'worker/executed-plan.json'): op_plan,
        str(job_path / 'worker/norm-operation-runtime.json'): runtime, str(job_path / 'worker/norm-operation.json'): exported}
    real_read, real_sha = reader.read, reader.sha
    try:
        active = copy.deepcopy(mapping)
        reader.read = lambda path: active[str(path)]
        reader.sha = lambda path: Path(path).name if '/sources/' in str(path) else sha_values[str(path)]
        check('synthetic_full_source_runtime_admission', reader.admitted(job_path, prespec)[5]['completed'])
        failures = [('completed_receipt_over120_rejected', str(job_path / 'receipt.json'), 'wall_seconds', 120.001),
            ('actual_architecture_mismatch_rejected', str(job_path / 'worker/norm-operation-runtime.json'), 'GPU_capability', [12, 0]),
            ('actual_affinity_mismatch_rejected', str(job_path / 'worker/norm-operation-runtime.json'), 'CPU_affinity', [2, 3]),
            ('actual_training_call_rejected', str(job_path / 'worker/norm-operation-runtime.json'), 'training_calls', 1),
            ('source_snapshot_closure_mismatch_rejected', str(job_path / 'launch.json'), 'source_sha256', {}),
            ('missing_six_rank_repeatability_rejected', capture_path, 'same_implementation_repeatability', []),
            ('operation_unadmitted_rejected', str(job_path / 'sources' / ('f' * 64)), 'dispatch_admitted', False),
            ('worker_accuracy_claim_rejected', str(job_path / 'worker/norm-operation.json'), 'native_and_candidate_accuracy', 'PASS')]
        for name, path, key, value in failures:
            active = copy.deepcopy(mapping); active[path][key] = value
            try:
                reader.admitted(job_path, prespec)
            except ValueError:
                check(name, True)
            else:
                raise AssertionError(name)
    finally:
        reader.read, reader.sha = real_read, real_sha
    with tempfile.TemporaryDirectory(prefix='e2b-norm-reader-proof-') as directory:
        path = Path(directory) / 'toy.safetensors'
        arrays = {'native.Y': [0x3f80] * 8, 'candidate.Y': [0x3f80] * 8}
        cursor, header, payload = 0, {}, b''
        for name, values in arrays.items():
            raw = struct.pack('<' + 'H' * len(values), *values)
            header[name] = {'dtype': 'BF16', 'shape': [1, 2, 4], 'data_offsets': [cursor, cursor + len(raw)]}
            cursor += len(raw); payload += raw
        raw_header = json.dumps(header, separators=(',', ':')).encode()
        path.write_bytes(struct.pack('<Q', len(raw_header)) + raw_header + payload)
        metadata = reader.fixture_bytes(path, {name: ([1, 2, 4], {'BF16'}) for name in arrays})
        mapped = reader.TensorFile(path, metadata)
        check('lazy_BF16_row_address_contract', list(mapped.bits('native.Y', 1)) == [0x3f80] * 4)
        try:
            mapped.bits('native.Y', 2)
        except ValueError:
            check('row_out_of_bounds_rejected', True)
        else:
            raise AssertionError('Out-of-bounds row admitted')
        mapped.close()
        raw = bytearray(path.read_bytes()); raw[-2:] = struct.pack('<H', 0x7f80); path.write_bytes(raw)
        try:
            reader.fixture_bytes(path, {name: ([1, 2, 4], {'BF16'}) for name in arrays})
        except ValueError:
            check('full_nonfinite_payload_rejected', True)
        else:
            raise AssertionError('Nonfinite full output admitted')
        default = subprocess.run([sys.executable, reader.__file__, '--plan', '/does/not/exist', '--job', '/does/not/exist',
            '--output', str(Path(directory) / 'must-not-exist.json')], text=True, capture_output=True, timeout=10, check=True)
        check('default_off_no_input_or_output_access', json.loads(default.stdout)['tensor_payload_reads'] == 0
              and not (Path(directory) / 'must-not-exist.json').exists())
    check('no_Torch_NumPy_or_GPU_framework_imports', 'torch' not in sys.modules and 'numpy' not in sys.modules)
    report = {'schema': 'e2b_norm_fp64_reader_cpu_proof_v1', 'PASS': True, 'checks': checks,
        'reader_sha256': reader.sha(reader.__file__), 'proof_source_sha256': reader.sha(__file__),
        'actual_fixture_or_numerical_outputs_read': False, 'synthetic_only': True,
        'FP64_analytic_reference_and_selector_reused': True, 'direct_binary64_RNE_oracle_reused': True,
        'framework_imports': [], 'GPU_calls': 0, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    assert report['wall_seconds'] <= 120 and report['peak_RSS_bytes'] <= 2 * 1024**3
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'PASS': True, 'checks': len(checks), 'output': str(args.output),
        'wall_seconds': report['wall_seconds'], 'peak_RSS_bytes': report['peak_RSS_bytes']}))


if __name__ == '__main__':
    main()
