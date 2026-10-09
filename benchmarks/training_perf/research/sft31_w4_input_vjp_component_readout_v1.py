"""CPU-only independent readout of the retained original-axis W4 VJP attempt."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_w4_gate_input_vjp_component_gpu2_v2_r1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scalar_bf16_grid(value):
    if not value:
        return value
    _, exponent = math.frexp(abs(value))
    spacing = math.ldexp(1., max(-133, exponent - 8))
    return math.copysign(round(abs(value) / spacing) * spacing, value)


def main(output):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    started = time.monotonic()
    receipt = json.loads((JOB / 'receipt.json').read_text())
    raw_path = JOB / 'worker/w4-input-vjp-component.json'
    raw = json.loads(raw_path.read_text())
    manifest_path = HERE / 'sft31-custom-w4-input-vjp-component-v2-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    plan_path = HERE / 'sft31-custom-w4-input-vjp-component-v1-plan.json'
    plan = json.loads(plan_path.read_text())
    require(receipt['exit_code'] == 1 and not receipt['timed_out'], 'Unexpected terminal state')
    require(raw['status'] == 'failed_component_probe' and 'accuracy budget failed' in raw['error'], 'Unexpected probe failure')
    require(raw['GPU'] == 2 and raw['UUID'] == 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'Device scope changed')
    require(raw['plan_sha256'] == sha(plan_path) and raw['represented_weight_sha256'] == plan['actual_inputs']['represented_dense_weight_sha256'], 'Weight/plan mismatch')
    require(raw['represented_weight_byte_exact'] is True and raw['BF16_reduced_precision_reduction'] is False, 'Represented-weight/native contract not attested')
    for path, digest in manifest['source_sha256'].items():
        require(sha(JOB / 'sources' / digest) == digest, 'Archived source mismatch: ' + path)
    operation = raw['operations']['full1024']
    require(set(raw['operations']) == {'full1024'} and not operation['ABBA_timings'], 'Unmeasured scope overstated')
    proof_path = Path(operation['proof_path'])
    require(sha(proof_path) == operation['proof_sha256'], 'Proof digest mismatch')
    tensors = load_file(str(proof_path))
    native, candidate, recorded = (tensors[key] for key in ('native16', 'candidate16', 'recorded_native16'))
    require(native.shape == (1024, 5376) and torch.isfinite(native).all(), 'Invalid full output')
    require(torch.equal(native.view(torch.uint8), candidate.view(torch.uint8)) and torch.equal(native.view(torch.uint8), recorded.view(torch.uint8)), 'Full candidate/native/recorded bytes differ')
    rows, columns = operation['sample_rows'], operation['sample_columns']
    require(len(rows) == 16 and len(columns) == 64, 'Sample coverage changed')
    reference = tensors['reference64_sample']
    require(torch.equal(native[rows][:, columns], tensors['sampled_native16']) and torch.equal(candidate[rows][:, columns], tensors['sampled_candidate16']), 'Sample does not match full arrays')
    cpu_reference = tensors['represented_gO16_selected'].double().matmul(tensors['represented_W16_selected'].double())
    cpu_FP64_reference_max_abs_difference = float((cpu_reference - reference).abs().max())
    rms = float(reference.square().mean().sqrt())
    sampled = tensors['sampled_native16'].double()
    outliers = []
    for r, row in enumerate(rows):
        for c, column in enumerate(columns):
            target = float(reference[r, c])
            floor = scalar_bf16_grid(target)
            ulp = math.ldexp(1., max(-126, math.floor(math.log2(abs(floor)))) - 7) if floor else math.ldexp(1., -133)
            error = abs(float(sampled[r, c]) - target)
            limit = 1.5 * ulp + 1e-6 * rms
            if error > limit:
                products = (tensors['represented_gO16_selected'][r].double() * tensors['represented_W16_selected'][:, c].double()).tolist()
                exact_sum = math.fsum(products)
                reference_error = abs(exact_sum - target)
                reference_limit = 32 * math.ulp(1.) * math.fsum(abs(value) for value in products)
                require(reference_error <= reference_limit and scalar_bf16_grid(exact_sum) == floor, 'Outlier FP64 reference/RNE disagrees with independent CPU fsum')
                outliers.append({'row': row, 'column': column, 'CPU_fsum': exact_sum, 'retained_GPU_FP64': target, 'FP64_reference_absolute_error': reference_error, 'FP64_reference_precision_limit': reference_limit, 'native_and_candidate': float(sampled[r, c]), 'absolute_error': error, 'predeclared_limit': limit, 'BF16_ULP_error': error / ulp, 'reference_to_rounded_BF16_error': abs(floor - target)})
    require([(x['row'], x['column']) for x in outliers] == [(x['row'], x['column']) for x in operation['sampled_FP64_accuracy']['native']['element_outliers']], 'Outlier positions do not match raw report')
    row_error = (sampled - reference).square().mean(-1).sqrt()
    row_limit = .0045 * reference.square().mean(-1).sqrt() + 1e-6 * rms
    require(bool((row_error <= row_limit).all()), 'Unexpected row budget failure')
    require(operation['sampled_FP64_accuracy']['native'] == operation['sampled_FP64_accuracy']['candidate'], 'Exact arrays have inconsistent assessments')
    require(all(item['FP64_absolute_difference'] == 0 and item['FP64_correct_rounding_agrees'] for item in operation['CPU_fsum_checks']), 'Recorded CPU reference spot-check failed')
    require(raw['NVML_total_bytes'] <= 4 * 2**30 and raw['peak_allocator_allocated_bytes'] <= 2.5 * 2**30 and receipt['wall_seconds'] <= 90, 'Execution cost exceeded declaration')
    result = {'schema': 'sft31_custom_W4_VJP_component_independent_readout_v1', 'status': 'retained_failed_accuracy_attempt_verified', 'scope': raw['scope'], 'full1024_native_candidate_recorded_byte_exact': True, 'represented_weight_full_GPU_decode_byte_exact_attested': True, 'represented_weight_proof_limit': 'The executed pinned worker checked full GPU decoded bytes against CPU decompression and recorded its SHA; the temporary decoded tensor was not separately retained. This readout verifies the execution report, archived code and original represented-weight digest.', 'FP64_reference_CPU_matmul_byte_exact': torch.equal(cpu_reference, reference), 'FP64_reference_CPU_matmul_max_abs_difference': cpu_FP64_reference_max_abs_difference, 'predeclared_accuracy_budget': 'FAILED identically for native and candidate at two sampled near-cancellation coordinates; no tolerance relaxation', 'sampled_element_count': 1024, 'sampled_row_count': 16, 'sampled_row_RMSE_budget_pass': True, 'outliers_independently_CPU_fsum_checked': outliers, 'recorded_CPU_fsum_checks_count': len(operation['CPU_fsum_checks']), 'component_performance': None, 'tail13': 'Not executed: strict accuracy gate stopped before timing and tail case', 'decision': 'Candidate-specific regression is not observed on this captured full1024 output. The declared absolute accuracy gate remains failed. A separately labeled, bounded speed-only screen may decide whether further investigation is useful; it cannot promote numerical accuracy or training quality.', 'cold_costs_seconds': {key: raw[key] for key in ('CPU_read_and_dense_materialization_seconds', 'native_dense_H2D_seconds', 'candidate_original_packed_scales_H2D_seconds', 'debug_dequant_first_compile_and_execution_seconds')}, 'candidate_first_compile_and_execution_seconds': operation['candidate_first_compile_and_execution_seconds'], 'resources': {key: raw[key] for key in ('NVML_total_bytes', 'host_RSS_bytes', 'peak_allocator_allocated_bytes')}, 'whole_training_speedup': None, 'whole_training_DRAM_bytes': None, 'training_quality': 'unmeasured', 'evidence_sha256': {str(path): sha(path) for path in (raw_path, proof_path, JOB / 'receipt.json', JOB / 'launch.json', manifest_path, plan_path)}, 'archived_source_count': len(manifest['source_sha256']), 'CUDA_initialized_by_readout': torch.cuda.is_initialized(), 'readout_wall_seconds': time.monotonic() - started, 'readout_max_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    require(not result['CUDA_initialized_by_readout'], 'CPU reader initialized CUDA')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({key: result[key] for key in ('status', 'full1024_native_candidate_recorded_byte_exact', 'sampled_row_RMSE_budget_pass', 'readout_wall_seconds', 'readout_max_RSS_bytes')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
