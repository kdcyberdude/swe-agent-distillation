"""Prospective conditional FP32/BF16 envelope on every retained sampled element."""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_compact_backward_resume_20261008_gpu2_v1'
OUTPUT = Path(__file__).with_name('e2b-compact-backward-resume-20261008-cancellation-diagnostic-v1.json')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def tensors(path):
    with Path(path).open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        assert size <= 1 << 20
        header = json.loads(stream.read(size))
    return {key: np.memmap(path, mode='r', dtype={'BF16': '<u2', 'F64': '<f8'}[item['dtype']],
        offset=8 + size + item['data_offsets'][0], shape=tuple(item['shape']))
        for key, item in header.items() if key != '__metadata__'}, header


def bf16(values):
    return (np.asarray(values, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def exponent_range(bits):
    values = bf16(bits)
    assert np.isfinite(values).all()
    absolute = np.abs(values)
    nonzero = absolute[absolute > 0]
    assert nonzero.size
    minimum, maximum = float(nonzero.min()), float(nonzero.max())
    return {'nonzero_min_abs': minimum, 'max_abs': maximum,
        'minimum_binary_exponent': math.floor(math.log2(minimum)),
        'maximum_binary_exponent': math.floor(math.log2(maximum)),
        'finite': True, 'zero_count': int(np.count_nonzero(values == 0))}


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    assert set(os.sched_getaffinity(0)) <= {36, 37}
    assert not OUTPUT.exists(), 'Append-only report already exists'
    component_path = JOB / 'worker/component-readout.json'
    component = json.loads(component_path.read_text())
    operations, strict_gates = [], []
    evaluated = envelope_violations = 0
    for case in component['cases']:
        for operation in case['operations']:
            proof_path = Path(operation['proof'])
            assert sha(proof_path) == operation['proof_sha256']
            values, header = tensors(proof_path)
            reference, magnitude = values['reference64'], values['sum_absolute_products64']
            tokens = case['tokens']
            assert reference.shape == magnitude.shape == (8, len(operation['rows']), 256)
            assert values['matrix16_selected'].shape[-1] == values['operand16'].shape[1] == tokens
            assert np.isfinite(reference).all() and np.isfinite(magnitude).all()
            assert np.all(magnitude >= np.abs(reference))
            coefficient_range = exponent_range(values['matrix16_selected'])
            operand_range = exponent_range(values['operand16'])
            smallest = coefficient_range['nonzero_min_abs'] * operand_range['nonzero_min_abs']
            largest = coefficient_range['max_abs'] * operand_range['max_abs']
            normal = bool(smallest >= np.finfo(np.float32).tiny and largest <= np.finfo(np.float32).max)
            assert normal, 'Global extrema do not prove all nonzero represented products normal FP32'
            # BF16 factors have at most8 significant bits each. With the proven
            # normal exponent range, their product fits exactly in24-bit FP32.
            unit32, unitBF16 = 2**-24, 2**-8
            gamma = tokens * unit32 / (1 - tokens * unit32)
            accumulation = gamma * magnitude
            envelope = accumulation + unitBF16 * (np.abs(reference) + accumulation) + 2**-134
            arms = {}
            for name in ('native', 'candidate'):
                actual = bf16(values[name + '16'])
                assert actual.shape == reference.shape and np.isfinite(actual).all()
                absolute = np.abs(actual - reference)
                ratio = absolute / envelope
                bad = np.argwhere(absolute > envelope)
                maximum = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
                head, row_index, feature = map(int, maximum)
                evaluated += int(reference.size)
                envelope_violations += len(bad)
                original = operation['sampled_FP64_accuracy'][name]
                strict_gates.append({'tokens': tokens, 'operation': operation['operation'],
                    'arm': name, 'gate': 'per_head_FP64_strict',
                    'passed': original['passes_prespecified_component_budget'],
                    'elementwise_violations': original['elementwise_violations'],
                    'row_violation_coordinates': original['row_violation_coordinates']})
                arms[name] = {'elements': int(reference.size), 'conditional_envelope_violation_count': len(bad),
                    'maximum_error_over_envelope': float(ratio[maximum]),
                    'error_over_envelope_percentiles': dict(zip(('p50', 'p90', 'p99', 'p99.9'),
                        np.quantile(ratio, [.5, .9, .99, .999]).tolist())),
                    'worst_coordinate': {'index': [head, operation['rows'][row_index], feature],
                        'reference': float(reference[maximum]), 'actual': float(actual[maximum]),
                        'absolute_error': float(absolute[maximum]), 'sum_absolute_products': float(magnitude[maximum]),
                        'accumulation_envelope': float(accumulation[maximum]),
                        'final_BF16_envelope': float(envelope[maximum])},
                    'original_strict_pass': original['passes_prespecified_component_budget'],
                    'original_row_RMSE_all_pass': not original['row_violation_coordinates'],
                    'original_relative_RMSE': original['relative_rmse'],
                    'conditional_envelope_violation_coordinates': [[int(h), operation['rows'][int(r)], int(d)]
                        for h, r, d in bad[:32]]}
                for gate, result in operation['GQA_accuracy'].get(name, {}).items():
                    strict_gates.append({'tokens': tokens, 'operation': operation['operation'],
                        'arm': name, 'gate': 'GQA_' + gate,
                        'passed': result['passes_prespecified_component_budget'],
                        'elementwise_violations': result['elementwise_violations'],
                        'row_violation_coordinates': result['row_violation_coordinates'],
                        'relative_RMSE': result['relative_rmse']})
            operations.append({'tokens': tokens, 'operation': operation['operation'], 'proof_path': str(proof_path),
                'proof_sha256': operation['proof_sha256'], 'reference_shape': list(reference.shape),
                'full_original_T_terms': tokens, 'gamma_fullT': gamma,
                'coefficient_range': coefficient_range, 'operand_range': operand_range,
                'product_magnitude_conservative_range': [smallest, largest],
                'all_nonzero_products_normal_FP32_by_extrema_proof': normal,
                'all_represented_BF16_products_exact_FP32_by_significand_and_range': True,
                'arms': arms, 'original_operation_gate': operation['passes_numerical_gates']})
            del values, reference, magnitude, accumulation, envelope, actual, absolute, ratio
    failed = [gate for gate in strict_gates if not gate['passed']]
    assert len(strict_gates) == 28 and len(failed) == 2
    assert all(gate['tokens'] == 8166 and gate['operation'] == 'dQ' for gate in failed)
    assert not any(gate['row_violation_coordinates'] for gate in strict_gates)
    report = {'schema': 'e2b_compact_backward_resume_20261008_cancellation_diagnostic_v1',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'All_retained_sampled_coordinates_within_conditional_envelope_original_strict_failure_retained',
        'component_readout': {'path': str(component_path), 'sha256': sha(component_path)},
        'criterion_recorded_before_new_training_trajectory': True, 'same_represented_inputs': True,
        'element_criterion': 'r=stored same-input FP64 allT dot; S=stored allT sum(abs(products)); u32=2^-24; gamma_T=T*u32/(1-T*u32); E32=gamma_T*S; E=E32+2^-8*(abs(r)+E32)+2^-134. Compare abs(BF16actual-r)<=E separately for native/candidate on every retained sampled coordinate. This is a new diagnostic criterion and does not redefine original strictpass.',
        'assumption_audit': 'Global nonzero operand/coefficient extrema prove all nonzero product magnitudes normal finiteFP32 in all6proofs, without materializing products. Two representedBF16 factors have at most16 significant productbits and are thus exactFP32 at this range. AllT terms, including zeros, enter stored reference; conservative fullT gamma has no inferred tree/depth or probabilistic reduction.',
        'arithmetic_contract_limit': 'Candidate source usesBF16 operands/output with32F accumulator and DISALLOW_REDUCED_PRECISION_REDUCTION; native probe disables BF16 reduced reductions/TF32. Neither source nor vendor documentation records executed accumulation tree or guarantees every TensorCore partial addition follows the standard IEEE model. Envelope is conditional diagnostic consistency, not a proved hardware bound or numerical/training-quality promotion.',
        'summary': {'operation_proofs': len(operations), 'native_and_candidate_elements_evaluated': evaluated,
            'conditional_envelope_violations': envelope_violations,
            'maximum_error_over_envelope': max(arm['maximum_error_over_envelope'] for op in operations for arm in op['arms'].values()),
            'original_strict_gate_count': len(strict_gates), 'original_strict_gate_pass_count': len(strict_gates) - len(failed),
            'original_strict_failed_gates': failed, 'all_original_row_RMSE_gates_pass': True,
            'all_original_GQA_own_and_common_gates_pass': all(g['passed'] for g in strict_gates if g['gate'].startswith('GQA_'))},
        'operations': operations, 'original_strict_gates': strict_gates,
        'original_numerical_qualification': False, 'training_quality_qualification': False, 'best_configuration_promotion': False,
        'next_decision': 'Root may separately admit the NEW provisional matched six-update native-control/compact quality diagnostic, preserving original0.01nat repository-cluster upper95margin, finite/step/input/fullgradient/state guards and strictfalse. No automatic extension or promotion. Old component plan remains strictfailed; loose envelope alone cannot clear row/GQA failure or establish usefultrainingquality.',
        'primary_sources': [{'title': 'Higham and Mary standard rounding-error model/gamma_n', 'url': 'https://eprints.maths.manchester.ac.uk/2673/1/paper.pdf'},
            {'title': 'NVIDIA cuBLAS math modes and numerical behavior', 'url': 'https://docs.nvidia.com/cuda/cublas/index.html#cublassetmathmode'},
            {'title': 'NVIDIA floating-point dot products and associativity', 'url': 'https://docs.nvidia.com/cuda/floating-point/index.html'}],
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'max_RAM_GiB': 2,
            'elapsed_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'GPU_calls': 0, 'framework_imports': any(name in sys.modules for name in ('torch', 'jax', 'tensorflow'))},
        'script': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)}}
    assert envelope_violations == 0 and report['CPU_resources']['elapsed_seconds'] < 60
    assert not report['CPU_resources']['framework_imports']
    encoded = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with OUTPUT.open('x') as stream:
        stream.write(encoded)
    print(json.dumps({'output': str(OUTPUT), 'sha256': sha(OUTPUT), 'summary': report['summary'],
        'CPU_resources': report['CPU_resources']}, indent=2))


if __name__ == '__main__':
    main()
