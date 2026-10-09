"""Same-operand FP64 reuse and full-cost screen of the compiled SM89 dK/dV component."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def sum_accuracy(reference, actual, magnitude, rows, *, element_limit=None, row_limit=None,
                 description="FP64 sum of this arm's identical represented per-head BF16 outputs"):
    """Assess one represented eight-head BF16 sum against its exact FP64 sum."""
    import torch
    from contraction_accuracy_probe import percentiles, rounded_bf16
    rounded = rounded_bf16(reference)
    spacing = torch.pow(2., torch.floor(torch.log2(rounded.double().abs())).clamp_min(-126) - 7)
    absolute = (actual.double() - reference).abs()
    rms = float(reference.square().mean().sqrt())
    if element_limit is None:
        element_limit = 1.5 * spacing + 1e-6 * rms
    row_rms = reference.square().mean(-1).sqrt()
    row_error = absolute.square().mean(-1).sqrt()
    if row_limit is None:
        row_limit = .0045 * row_rms + 1e-6 * rms
    violations = (absolute > element_limit).nonzero()
    row_violations = (row_error > row_limit).nonzero()

    def coordinate(index):
        r, d = index
        return {'index': [rows[r], d], 'reference_fp64': float(reference[r, d]),
                'actual_bf16': float(actual[r, d]), 'absolute_error': float(absolute[r, d]),
                'element_limit': float(element_limit[r, d]),
                'sum_absolute_heads': float(magnitude[r, d])}

    worst = (absolute / element_limit).flatten().topk(16).indices.tolist()
    return {'passes_prespecified_component_budget': bool(torch.isfinite(actual).all())
                and not len(violations) and not len(row_violations),
            'reference': description,
            'elements': reference.numel(), 'finite': bool(torch.isfinite(actual).all()),
            'absolute_error': percentiles(absolute), 'error_in_bf16_ulp': percentiles(absolute / spacing),
            'element_limit': percentiles(element_limit),
            'relative_rmse': float(absolute.square().mean().sqrt() / rms),
            'elementwise_violations': [coordinate(index) for index in violations.tolist()],
            'row_violation_coordinates': [rows[index[0]] for index in row_violations.tolist()],
            'worst_by_budget_ratio': [coordinate([index // 256, index % 256]) for index in worst],
            'per_row': [{'key_row': rows[r], 'reference_rms': float(row_rms[r]),
                         'rmse': float(row_error[r]), 'limit': float(row_limit[r])}
                        for r in range(len(rows))]}


def common_sum_accuracy(reference_heads, actual, rows):
    """Propagate the declared per-head error allowance through the original GQA boundary."""
    import torch
    from contraction_accuracy_probe import percentiles, rounded_bf16
    rounded_heads = rounded_bf16(reference_heads).double()
    reference = rounded_heads.sum(0)
    head_spacing = torch.pow(2., torch.floor(torch.log2(rounded_heads.abs())).clamp_min(-126) - 7)
    sum_spacing = torch.pow(2., torch.floor(torch.log2(rounded_bf16(reference).double().abs())).clamp_min(-126) - 7)
    head_global_rms = float(reference_heads.square().mean().sqrt())
    sum_global_rms = float(reference.square().mean().sqrt())
    # Per-head allowance is 1.5 ULP from unrounded FP64; ideal rounding adds
    # at most .5 ULP. Triangle bounds retain head errors through cancellation.
    element_limit = (2 * head_spacing + 1e-6 * head_global_rms).sum(0)
    element_limit += 1.5 * sum_spacing + 1e-6 * sum_global_rms
    head_row_rms = reference_heads.square().mean(-1).sqrt()
    row_limit = (.0045 * head_row_rms + 1e-6 * head_global_rms
                 + .5 * head_spacing.square().mean(-1).sqrt()).sum(0)
    row_limit += .0045 * reference.square().mean(-1).sqrt() + 1e-6 * sum_global_rms
    magnitude = rounded_heads.abs().sum(0)
    result = sum_accuracy(reference, actual, magnitude, rows, element_limit=element_limit,
                          row_limit=row_limit,
                          description='COMMON FP64 sum of BF16-rounded full-reduction FP64 per-head contraction references')
    condition = magnitude / reference.abs()
    result['cancellation_condition_nonzero_reference'] = percentiles(condition[torch.isfinite(condition)])
    result['zero_common_reference_count'] = int((reference == 0).sum())
    return reference, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned source or represented input changed: ' + path)
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'decision': plan['decision']}))
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['uuid']:
        raise ValueError('Exact selected lease UUID required')
    import torch
    from safetensors.torch import load_file, save_file
    from contraction_probe import real_case, error, timed
    from contraction_accuracy_probe import assess
    from e2b_packed_kv_grad_cuda_resume_20261008 import load_library, packed_gradient
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    module = load_library()
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    report = {'schema': 'e2b_packed_kv_cuda_component_v1', 'plan_sha256': sha(args.plan),
              'source_sha256': plan['source_sha256'], 'decision': plan['decision'],
              'predeclared_budget': plan['numerical_budget'], 'GPU': torch.cuda.get_device_name(0),
              'operations': [], 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'scope': plan['qualification_scope']}
    for fixture in plan['fixtures']:
        directory = Path(fixture['directory'])
        case = real_case(directory)
        cpu = load_file(str(directory / 'local.safetensors'))
        query = torch.empty_strided(cpu['query'].shape, case['metadata']['strides']['query'],
                                   device='cuda', dtype=cpu['query'].dtype)
        query.copy_(cpu['query'])
        query = query[0]
        incoming = cpu['upstream_gradient'].to('cuda').transpose(1, 2)[0]
        tokens = case['tokens']
        if tokens != fixture['tokens']:
            raise ValueError('Retained geometry changed')
        for operation, matrix, operand in (('dK', case['dQ'][0], query), ('dV', case['AV'][0], incoming)):
            if list(matrix.stride()) != [tokens * tokens, tokens, 1] or list(operand.stride()) != [256, 2048, 1]:
                raise ValueError('Required original dense/interleaved layouts changed')
            if not bool(torch.isfinite(matrix).all() and torch.isfinite(operand).all()):
                raise ValueError('Nonfinite represented operands')
            offset = torch.arange(tokens, device='cuda')[:, None] - torch.arange(tokens, device='cuda')[None]
            outside = (offset < 0) | (offset >= 512)
            if bool(matrix[:, outside].ne(0).any()):
                raise ValueError('Nonzero product outside declared causal512 band')
            del offset, outside
            native = (lambda: (operand.transpose(-1, -2) @ matrix).transpose(-1, -2)
                      if operation == 'dK' else matrix.transpose(-1, -2) @ operand)
            candidate = lambda: packed_gradient(module, matrix, operand, operation=operation)
            head_sum = lambda output: output.reshape(1, 1, 8, tokens, 256).sum(2)[0, 0]
            _, expected = timed(native)
            _, actual = timed(candidate)
            expected_sum, actual_sum = head_sum(expected), head_sum(actual)
            prior = fixture['references'][operation]
            retained = load_file(prior['proof'])
            prior_rows = prior['rows']
            operands_equal = torch.equal(operand.cpu().contiguous().view(torch.uint8),
                                          retained['operand16'].contiguous().view(torch.uint8))
            weights_equal = torch.equal(matrix[:, :, prior_rows].cpu().contiguous().view(torch.uint8),
                                         retained['matrix16_columns'].contiguous().view(torch.uint8))
            if not operands_equal or not weights_equal:
                raise ValueError('Prior FP64 represented inputs differ; reference reuse forbidden')
            disagreement = (actual.float() - expected.float()).abs().flatten()
            worst_head = disagreement.topk(32).indices.tolist()
            del disagreement
            disagreement = (actual_sum.float() - expected_sum.float()).abs().flatten()
            worst_sum = disagreement.topk(32).indices.tolist()
            del disagreement
            rows = sorted(set(prior_rows) | {index // 256 % tokens for index in worst_head}
                          | {index // 256 for index in worst_sum})
            extra_rows = [row for row in rows if row not in prior_rows]
            if extra_rows:
                selected = matrix[:, :, extra_rows].transpose(-1, -2).double()
                reference_extra = (selected @ operand.double()).cpu()
                magnitude_extra = (selected.abs() @ operand.double().abs()).cpu()
                del selected
            positions = {row: (False, i) for i, row in enumerate(prior_rows)}
            positions.update({row: (True, i) for i, row in enumerate(extra_rows)})
            reference = torch.stack([reference_extra[:, positions[row][1]] if positions[row][0]
                                     else retained['reference64'][:, positions[row][1]] for row in rows], 1)
            magnitude = torch.stack([magnitude_extra[:, positions[row][1]] if positions[row][0]
                                     else retained['sum_absolute_products64'][:, positions[row][1]] for row in rows], 1)
            if extra_rows:
                del reference_extra, magnitude_extra
            sampled = {'native': expected[:, rows].cpu(), 'candidate': actual[:, rows].cpu()}
            accuracy = {name: assess(reference, output, magnitude, rows) for name, output in sampled.items()}
            sum_accuracy_results = {}
            common_sum_results = {}
            for name, output_sum in (('native', expected_sum), ('candidate', actual_sum)):
                head_values = sampled[name].double()
                sum_accuracy_results[name] = sum_accuracy(head_values.sum(0), output_sum[rows].cpu(),
                                                          head_values.abs().sum(0), rows)
                common_sum_reference, common_sum_results[name] = common_sum_accuracy(reference, output_sum[rows].cpu(), rows)
            proof = args.output / f'T{tokens}-{operation}-proof.safetensors'
            save_file({'matrix16_columns': matrix[:, :, rows].cpu().contiguous(),
                       'operand16': operand.cpu().contiguous(), 'reference64': reference,
                       'sum_absolute_products64': magnitude, 'native16_selected': sampled['native'],
                       'candidate16_selected': sampled['candidate'], 'native_GQA16': expected_sum[rows].cpu(),
                       'candidate_GQA16': actual_sum[rows].cpu(),
                       'common_GQA_reference64': common_sum_reference,
                       'native_GQA_reference64': sampled['native'].double().sum(0),
                       'candidate_GQA_reference64': sampled['candidate'].double().sum(0)}, str(proof))
            comparisons = {'per_head': error(expected, actual),
                           'after_original_GQA_head_sum': error(expected_sum, actual_sum),
                           'native_vs_prior_native_diagnostic': error(retained['native16_selected'], expected[:, prior_rows].cpu())}
            output_strides = {'native': list(expected.stride()), 'candidate': list(actual.stride())}
            del reference, magnitude, sampled, retained, expected, actual, expected_sum, actual_sum
            measurements = []
            for block in range(3):
                for name, function in (('native', native), ('candidate', candidate), ('candidate', candidate), ('native', native)):
                    duration, output = timed(function)
                    measurements.append({'block': block, 'implementation': name, 'complete_per_head_ms': duration})
                    del output
                medians = {name: statistics.median(row['complete_per_head_ms'] for row in measurements
                                                    if row['implementation'] == name) for name in ('native', 'candidate')}
                if block == 0 and medians['candidate'] > 1.2 * medians['native']:
                    break
            sum_measurements = []
            for name, function in (('native', native), ('candidate', candidate), ('candidate', candidate), ('native', native)):
                duration, output = timed(lambda: head_sum(function()))
                sum_measurements.append({'implementation': name, 'complete_with_GQA_ms': duration})
                del output
            sum_medians = {name: statistics.median(row['complete_with_GQA_ms'] for row in sum_measurements
                                                    if row['implementation'] == name) for name in ('native', 'candidate')}
            qualified = all(result['passes_prespecified_component_budget'] for result in
                            [*accuracy.values(), *sum_accuracy_results.values(), *common_sum_results.values()])
            report['operations'].append({'tokens': tokens, 'operation': operation, 'fixture': str(directory),
                'incoming_operand_stride': list(operand.stride()), 'matrix_stride': list(matrix.stride()),
                'output_strides': output_strides, 'rows': rows, 'prior_FP64_rows_reused': prior_rows,
                'new_FP64_rows': extra_rows, 'prior_reference_sha256': sha(prior['proof']),
                'reference_reuse_same_input': {'operand_bytes_exact': operands_equal, 'matrix_column_bytes_exact': weights_equal},
                'sampled_FP64_accuracy': accuracy, 'original_GQA_same_head_FP64_sum_accuracy': sum_accuracy_results,
                'original_GQA_common_contraction_reference_accuracy': common_sum_results,
                'passes_all_numerical_gates': qualified, 'comparisons': comparisons,
                'proof_path': str(proof), 'proof_sha256': sha(proof), 'measurements': measurements,
                'median_complete_per_head_ms': medians, 'component_speedup': medians['native'] / medians['candidate'],
                'sum_measurements': sum_measurements, 'median_complete_with_GQA_ms': sum_medians,
                'with_GQA_component_speedup': sum_medians['native'] / sum_medians['candidate'],
                'early_stop_slower': medians['candidate'] > 1.2 * medians['native'],
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'limits': plan['qualification_scope']})
            with (args.output / 'component-readout.json').open('w') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
            print(json.dumps({'tokens': tokens, 'operation': operation, 'numerically_qualified': qualified,
                              'speedup': medians['native'] / medians['candidate']}), flush=True)
            if time.monotonic() - began > 150:
                raise TimeoutError('Bounded component budget exceeded')
        del case, cpu, query, incoming, matrix, operand
        torch.cuda.empty_cache()
    report['elapsed_seconds'] = time.monotonic() - began
    with (args.output / 'component-readout.json').open('w') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
