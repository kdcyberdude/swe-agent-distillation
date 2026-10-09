"""Read-only NumPy/mmap audit of retained compact-backward cancellation evidence."""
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
OUTPUT = Path(__file__).with_name('e2b-compact-backward-resume-20261008-independent-outlier-audit.json')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def tensors(path):
    with Path(path).open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        assert size <= 1 << 20
        header = json.loads(stream.read(size))
    result = {}
    for key, item in header.items():
        if key == '__metadata__':
            continue
        dtype = {'BF16': '<u2', 'F64': '<f8', 'F32': '<f4', 'F16': '<f2',
            'I64': '<i8', 'I32': '<i4', 'U8': 'u1', 'BOOL': '?'}[item['dtype']]
        result[key] = np.memmap(path, mode='r', dtype=dtype,
            offset=8 + size + item['data_offsets'][0], shape=tuple(item['shape']))
    return result, header


def bf16(values):
    return (np.asarray(values, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)


def rounded_bf16(value):
    _, exponent = math.frexp(abs(value))
    spacing = math.ldexp(1., max(exponent - 8, -133))
    return math.copysign(round(abs(value) / spacing) * spacing, value)


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    assert set(os.sched_getaffinity(0)) <= {36, 37}
    assert not OUTPUT.exists(), 'Append-only report already exists'
    job, launch, receipt = [read(JOB / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    component = read(JOB / 'worker/component-readout.json')
    plan_path = Path(job['command'][job['command'].index('--plan') + 1])
    plan = read(plan_path)
    assert receipt['reason'] == 'completed' and receipt['exit_code'] == 0 and not receipt['timed_out']
    assert receipt['wall_seconds'] <= job['timeout_seconds'] == 180
    assert job['gpus'] == launch['gpus'] == receipt['gpus'] == [2]
    assert launch['uuids'] == ['GPU-ef79a5da-b848-4f9d-0757-fef2c475b445']
    assert sha(JOB / 'job.json') == launch['job_sha256']
    assert job['source_sha256'] == launch['source_sha256']
    assert component['plan_sha256'] == sha(plan_path)
    assert component['source_sha256'] == plan['source_sha256']
    checked = []
    for path, digest in job['source_sha256'].items():
        assert sha(path) == digest, path
        snapshot = JOB / 'sources' / digest
        assert snapshot.is_file() and sha(snapshot) == digest, path
        checked.append({'path': path, 'sha256': digest, 'executed_snapshot_matches': True})
    cases, proofs = [], []
    for case in component['cases']:
        operation = next(item for item in case['operations'] if item['operation'] == 'dQ')
        path = Path(operation['proof'])
        assert sha(path) == operation['proof_sha256']
        values, header = tensors(path)
        tokens, rows = case['tokens'], operation['rows']
        assert values['matrix16_selected'].shape == (8, len(rows), tokens)
        assert values['operand16'].shape == (8, tokens, 256)
        fixture_values, fixture_header = tensors(Path(case['fixture']) / 'local.safetensors')
        key = fixture_values['key']
        assert key.shape == (1, 1, tokens, 256)
        assert all(np.array_equal(values['operand16'][head], key[0, 0]) for head in range(8))
        for index, row in enumerate(rows):
            valid = np.arange(tokens)
            outside = (valid > row) | (row - valid >= 512)
            assert np.all((values['matrix16_selected'][:, index, outside] & 0x7fff) == 0)
        strict = {name: {'pass': item['passes_prespecified_component_budget'],
            'elementwise_violations': item['elementwise_violations'],
            'row_violation_coordinates': item['row_violation_coordinates'],
            'relative_rmse': item['relative_rmse'],
            'reference_global_RMS': item['reference_global_rms_assessed_entries']}
            for name, item in operation['sampled_FP64_accuracy'].items()}
        cases.append({'tokens': tokens, 'all_numerical_gates_pass': case['all_numerical_gates_pass'],
            'operation_gates': {item['operation']: item['passes_numerical_gates'] for item in case['operations']},
            'dQ_strict': strict, 'compact_dS_byte_check': case['compact_VJP_byte_check'],
            'complete_backward_ms': case['median_complete_backward_ms'], 'component_speedup': case['component_speedup'],
            'represented_dQ_operand_matches_actual_fixture_key_all8heads': True,
            'selected_coefficient_rows_causal512_outside_band_zero': True,
            'full_T_terms_per_reference': tokens, 'selected_rows': rows})
        proofs.append({'path': str(path), 'sha256': sha(path), 'header': header})
        if tokens != 8166:
            continue
        head, row, feature = 3, 500, 201
        index = rows.index(row)
        weights, operand = bf16(values['matrix16_selected'][head, index]), bf16(values['operand16'][head])
        products = weights * operand[:, feature]
        exact = math.fsum(products)
        magnitude = math.fsum(abs(item) for item in products)
        assert exact == values['reference64'][head, index, feature]
        assert magnitude == values['sum_absolute_products64'][head, index, feature]
        assert np.array_equal(products.astype(np.float32).astype(np.float64), products)
        assert np.all((products == 0) | ((np.abs(products) >= np.finfo(np.float32).tiny)
            & np.isfinite(products.astype(np.float32))))
        references = np.array([math.fsum(weights * operand[:, column]) for column in range(256)])
        assert np.array_equal(references, values['reference64'][head, index])
        ulp = math.ldexp(1., max(math.floor(math.log2(abs(rounded_bf16(exact)))), -126) - 7)
        global_rms = strict['native']['reference_global_RMS']
        strict_limit = 1.5 * ulp + 1e-6 * global_rms
        row_rms = math.sqrt(math.fsum(references * references) / 256)
        arms = {}
        for name in ('native', 'candidate'):
            actual = float(bf16(values[name + '16'][head, index, feature]))
            actual_row = bf16(values[name + '16'][head, index])
            row_error = math.sqrt(math.fsum((actual_row - references)**2) / 256)
            arms[name] = {'actual': actual, 'absolute_error': abs(actual - exact),
                'error_in_BF16_ULP': abs(actual - exact) / ulp,
                'strict_element_limit': strict_limit, 'strict_element_pass': abs(actual - exact) <= strict_limit,
                'row_RMSE': row_error, 'original_row_RMSE_limit': .0045 * row_rms + 1e-6 * global_rms,
                'original_row_RMSE_pass': row_error <= .0045 * row_rms + 1e-6 * global_rms}
        unit32, unitBF16 = 2**-24, 2**-8
        gamma = tokens * unit32 / (1 - tokens * unit32)
        accumulation_bound = gamma * magnitude
        final_bound = accumulation_bound + unitBF16 * (abs(exact) + accumulation_bound) + 2**-134
        outlier = {'coordinate': [head, row, feature], 'original_T_terms': tokens,
            'nonzero_products': int(np.count_nonzero(products)), 'math_fsum_reference': exact,
            'stored_FP64_reference_exactly_matches': True, 'stored_sum_absolute_products_exactly_matches': True,
            'all256_feature_row_references_exactly_match_independent_allT_math_fsum': True,
            'sum_absolute_products': magnitude, 'cancellation_condition': magnitude / abs(exact),
            'represented_products_exact_normal_FP32_or_zero_at_failed_coordinate': True,
            'correctly_rounded_BF16_reference': rounded_bf16(exact), 'BF16_ULP': ulp,
            'reference_row_RMS': row_rms, 'reference_assessed_global_RMS': global_rms, 'arms': arms,
            'candidate_minus_native_absolute_error': arms['candidate']['absolute_error'] - arms['native']['absolute_error'],
            'conservative_conditional_forward_bound': {'n': tokens, 'u_FP32': unit32, 'gamma_n': gamma,
                'accumulation_absolute_bound': accumulation_bound, 'u_BF16': unitBF16,
                'final_BF16_absolute_bound': final_bound,
                'native_error_divided_by_bound': arms['native']['absolute_error'] / final_bound,
                'candidate_error_divided_by_bound': arms['candidate']['absolute_error'] / final_bound}}
    report = {'schema': 'e2b_compact_backward_resume_20261008_independent_outlier_audit_v1',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'verdict': 'Strict T8166 dQ gate correctly fails both arms. Cancellation explains sensitivity, but candidate is oneBF16ULP farther fromFP64 at this coordinate. No candidate-only defect is established; original screen admission remains unfulfilled.',
        'strict_numerical_qualified': False, 'training_admitted': False, 'training_quality_qualified': False,
        'job_admission': {'receipt': receipt, 'job_sha256': sha(JOB / 'job.json'),
            'launch_sha256': sha(JOB / 'launch.json'), 'component_readout_sha256': sha(JOB / 'worker/component-readout.json'),
            'plan_sha256': sha(plan_path), 'executed_source_and_snapshot_checks': checked},
        'cases': cases, 'outlier': outlier, 'dQ_proofs': proofs,
        'representation_audit': {'source_contract': 'Same actual selected pointer-path represented BF16 dS and BF16 key for both arms; FP64 reference uses every originalT coefficient. Candidate selects halo coordinates with origin=max(0,qblock64-576), width640+T%64; source-checked causal support covers all nonzero original columns. FullT zeros are accounted for, not dropped from the reference.',
            'compact_dS_check': 'Executed pinned probe compares native backward_packed_halo output and compact_backward with int16 rawbits over full halo; it aborts on mismatch. Both recorded checks have0 mismatches:40,505,344 and44,433,408 BF16elements. The independently checked newTU retains original product/full-row reduction/haloepilogue and removes only denseallocation/emission.',
            'limitation': 'Full native/candidate compact halo tensors were not exported. CPU audit independently verifies pinned gate/source/receipt and stored selected dS coefficients, but cannot rerun the entire80–89MB CUDA byte comparison on CPU. No GPU repeat was performed.',
            'candidate_compute_source': 'cublasGemmBatchedEx BF16 operands/output, CUBLAS_COMPUTE_32F, explicit CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION, alpha1/beta0. Native probe disables BF16 reduced-precision reduction and TF32. Exact internal accumulation order/treedepth is not recorded and not assumed.'},
        'prospective_diagnostic_criterion': {'status': 'Proposal only; distinct from retained strictpass and numerical/training promotion.',
            'element_model': 'For same represented inputs r=sum(a_i*b_i), S=sum(abs(a_i*b_i)), u32=2^-24, gamma_n=n*u32/(1-n*u32). Under standard FP32 rounding with no overflow/underflow and at mostn accumulation stages, E32=gamma_n*S. After final BF16 RNE use E=E32+2^-8*(abs(r)+E32)+2^-134. Count conservatively n=full originalT; do not claim observed treedepth, sqrt(n), gamma_log2(n), or zero-skipping.',
            'assumptions': 'Exact represented BF16 products are separately verified normalFP32 orzero where claimed. cuBLAS declares32F accumulator/reductions; documentation does not give this executed TensorCore algorithm an IEEE-per-add guarantee or a tree. Thus the gamma_n model is a conservative conditional diagnostic envelope, not a proved universal bound for the unobserved hardware algorithm.',
            'gate_scope': 'Prospectively assess both arms independently on all retained sampled coordinates. Keep finite/allterms/source/compactbytes checks; retain original strict violations and original .0045 rowRMS+1e-6 globalRMS and separate GQA own/common gates. Exceeding envelope is a blocker; falling inside labels cancellation-consistent only and never clears failed strict qualification or a failed row metric.',
            'weakness': 'FullT envelope here is3.40e-8, roughly219times candidateerror and4.90times magnitude of exact answer. Such a loose bound is insufficient alone for training or quality promotion.',
            'next_decision': 'No repeated successful GPU component checks. Root may create a NEW explicitly provisional bounded short-training diagnostic using the prospective cancellation criterion plus all original row/GQA gates, with retained commonreset/full gradients/losses/states and stop rules. Its rationale is botharms strictfailure at one strongly cancelling coordinate, fullrowRMS passes, byteexact dS and large complete-component saving. Do not relabel original planpass; heldout quality and equivalent-quality throughput/energy remain required before bestconfiguration promotion.'},
        'primary_sources': [
            {'title': 'Higham and Mary, A New Approach to Probabilistic Rounding Error Analysis', 'url': 'https://eprints.maths.manchester.ac.uk/2673/1/paper.pdf', 'scope': 'Standard deterministic gamma_n=nu/(1-nu) constant; this audit uses deterministic bound, no probabilistic improvement.'},
            {'title': 'NVIDIA Floating Point and IEEE754', 'url': 'https://docs.nvidia.com/cuda/floating-point/index.html', 'scope': 'Operation order and FMA affect dot accuracy; mathematically identical contractions can differ.'},
            {'title': 'NVIDIA cuBLAS numerical behavior and math modes', 'url': 'https://docs.nvidia.com/cuda/cublas/index.html#cublassetmathmode', 'scope': 'DISALLOW_REDUCED_PRECISION_REDUCTION requires accumulator-type reductions;32F compute supportsBF16 operands/output. It does not identify executed dot tree or prove an IEEE per-add TensorCore path.'}],
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'max_RAM_GiB': 2,
            'elapsed_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'GPU_calls': 0, 'framework_imports': any(name in sys.modules for name in ('torch', 'tensorflow', 'jax'))},
        'audit_source': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)}}
    assert report['CPU_resources']['elapsed_seconds'] < 120 and not report['CPU_resources']['framework_imports']
    with OUTPUT.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'report': str(OUTPUT), 'sha256': sha(OUTPUT), 'outlier': outlier,
        'CPU_resources': report['CPU_resources']}, indent=2))


if __name__ == '__main__':
    main()
