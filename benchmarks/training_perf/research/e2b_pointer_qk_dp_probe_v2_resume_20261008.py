"""Default-off same-input FP64 and complete-cost screen of pointer QK/dP."""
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


def assess(reference, actual, magnitude, rows):
    """Original strict BF16 budget, with width derived from this 577-column output."""
    import torch
    from contraction_accuracy_probe import ordered_bits, percentiles, rounded_bf16
    heads, row_count, width = reference.shape
    if actual.shape != reference.shape or row_count != len(rows):
        raise ValueError('Numerical reference/output geometry differs')
    rounded = rounded_bf16(reference)
    spacing = torch.pow(2., torch.floor(torch.log2(rounded.double().abs())).clamp_min(-126) - 7)
    rms = float(reference.square().mean().sqrt())
    absolute = (actual.double() - reference).abs()
    row_rms = reference.square().mean(-1).sqrt()
    row_error = absolute.square().mean(-1).sqrt()
    element_limit = 1.5 * spacing + 1e-6 * rms
    row_limit = .0045 * row_rms + 1e-6 * rms
    violations = (absolute > element_limit).nonzero()
    row_violations = (row_error > row_limit).nonzero()
    steps = (ordered_bits(actual) - ordered_bits(rounded)).abs().double()
    nearzero = reference.abs() <= 1e-6 * rms
    condition = magnitude / reference.abs()
    finite_condition = condition[torch.isfinite(condition)]

    def coordinate(index):
        head, row, column = index
        return {'index': [head, rows[row], column], 'reference_fp64': float(reference[head, row, column]),
                'actual_bf16': float(actual[head, row, column]), 'absolute_error': float(absolute[head, row, column]),
                'element_limit': float(element_limit[head, row, column]),
                'error_in_bf16_ulp': float(absolute[head, row, column] / spacing[head, row, column]),
                'steps_from_correct_rounding': int(steps[head, row, column]),
                'sum_absolute_products': float(magnitude[head, row, column]),
                'condition': float(condition[head, row, column]) if torch.isfinite(condition[head, row, column]) else None}

    worst = (absolute / element_limit).flatten().topk(16).indices.tolist()
    return {'passes_prespecified_component_budget': bool(torch.isfinite(actual).all())
                and not len(violations) and not len(row_violations),
            'width': width, 'elements': reference.numel(), 'finite': bool(torch.isfinite(actual).all()),
            'reference_global_rms_assessed_entries': rms, 'absolute_error': percentiles(absolute),
            'error_divided_by_global_rms': percentiles(absolute / rms),
            'error_in_bf16_ulp': percentiles(absolute / spacing), 'steps_from_correct_rounding': percentiles(steps),
            'relative_rmse': float(absolute.square().mean().sqrt() / rms),
            'per_head_row': [{'head': h, 'query_row': rows[r], 'reference_rms': float(row_rms[h, r]),
                              'rmse': float(row_error[h, r]), 'limit': float(row_limit[h, r])}
                             for h in range(heads) for r in range(row_count)],
            'elementwise_violations': [coordinate(index) for index in violations.tolist()],
            'row_violation_coordinates': [[h, rows[r]] for h, r in row_violations.tolist()],
            'worst_by_budget_ratio': [coordinate([index // (row_count * width), index // width % row_count,
                                                 index % width]) for index in worst],
            'nearzero': {'definition': 'abs(ref)<=1e-6 assessed global RMS', 'count': int(nearzero.sum()),
                         'max_absolute_error': float(absolute[nearzero].max()) if nearzero.any() else 0.,
                         'max_bf16_steps': float(steps[nearzero].max()) if nearzero.any() else 0.},
            'cancellation_condition_nonzero_reference': percentiles(finite_condition),
            'zero_reference_count': int((reference == 0).sum()),
            'exact_zero_with_nonzero_absolute_product_sum': int(((reference == 0) & (magnitude != 0)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned source/input changed: ' + path)
    if not args.run:
        print(json.dumps({'status': 'PREPARED_DEFAULT_OFF', 'GPU_calls': 0, 'decision': plan['decision']}))
        return
    if not plan['GPU_probe_admitted']:
        raise ValueError('Root must admit a sealed compiled-library plan before GPU execution')
    if str(Path(plan['library'])) not in plan['source_sha256']:
        raise ValueError('Compiled library must be explicitly pinned')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['uuid']:
        raise ValueError('Exactly the selected lease UUID must be visible')
    import torch
    from safetensors.torch import load_file, save_file
    from contraction_probe import error, timed
    from e2b_pointer_qk_dp_resume_20261008 import load_library
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    module = load_library(Path(plan['library']))
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    report = {'schema': 'e2b_pointer_qk_dp_component_v1', 'plan_sha256': sha(args.plan),
              'source_sha256': plan['source_sha256'], 'decision': plan['decision'],
              'scope': plan['qualification_scope'], 'numerical_budget': plan['numerical_budget'],
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'GPU': torch.cuda.get_device_name(0),
              'operations': []}
    for fixture in plan['fixtures']:
        directory = Path(fixture['directory'])
        cpu = load_file(str(directory / 'local.safetensors'))
        metadata = json.loads((directory / 'local.json').read_text())
        tensors = {}
        for name in ('query', 'key', 'value'):
            tensors[name] = torch.empty_strided(cpu[name].shape, metadata['strides'][name],
                                                device='cuda', dtype=cpu[name].dtype)
            tensors[name].copy_(cpu[name])
        query, key, value = (tensors[name] for name in ('query', 'key', 'value'))
        incoming = cpu['upstream_gradient'].to('cuda').transpose(1, 2)[0]
        tokens = query.shape[-2]
        if tokens != fixture['tokens'] or metadata['sliding_window'] != 512:
            raise ValueError('Retained local geometry changed')
        tail, blocks = (-tokens) % 64, (tokens + 63) // 64
        padded = blocks * 64
        declared_rows = {0, 1, 63, 64, 127, 511, 512, tokens - 2, tokens - 1,
                         *range(0, padded, max(1, tokens // 32)), *range(tokens, padded)}
        for operation, operand, shared in (('QK', query[0], key), ('dP', incoming, value)):
            if list(operand.stride()) != [256, 2048, 1] or not shared.is_contiguous():
                raise ValueError('Required original interleaved/shared layouts changed')
            if not bool(torch.isfinite(operand).all() and torch.isfinite(shared).all()):
                raise ValueError('Nonfinite represented operands')

            def native():
                rows = torch.nn.functional.pad(operand.unsqueeze(0), (0, 0, 0, tail)).reshape(1, 8, blocks, 64, 256)
                tiles = torch.nn.functional.pad(shared, (0, 0, 512, tail + 1)).unfold(-2, 577, 64)
                return torch.matmul(rows, tiles)

            candidate = lambda: module.product(operand, shared, tokens)
            _, expected = timed(native)
            _, actual = timed(candidate)
            required_shape = (1, 8, blocks, 64, 577)
            if tuple(expected.shape) != required_shape or tuple(actual.shape) != required_shape:
                raise ValueError('Compact output shape changed')
            expected, actual = expected.reshape(8, padded, 577), actual.reshape(8, padded, 577)
            if not bool(torch.isfinite(expected).all() and torch.isfinite(actual).all()):
                save_file({name: tensor.contiguous() for name, tensor in {'operand16': operand.cpu().contiguous(), 'shared16': shared.cpu().contiguous(),
                           'native16': expected.cpu(), 'candidate16': actual.cpu()}.items()},
                          str(args.output / f'T{tokens}-{operation}-nonfinite-proof.safetensors'))
                raise ValueError('Nonfinite component output; proof retained')
            disagreement = (actual.float() - expected.float()).abs().flatten()
            worst = disagreement.topk(32).indices.tolist()
            del disagreement
            rows = sorted(declared_rows | {index // 577 % padded for index in worst})
            positions = torch.tensor(rows, device='cuda')
            key_indices = (positions // 64 * 64 - 512)[:, None] + torch.arange(577, device='cuda')[None]
            valid = (key_indices >= 0) & (key_indices < tokens)
            shared16 = shared[0, 0][key_indices.clamp(0, tokens - 1)].masked_fill(~valid[..., None], 0.)
            selected_operand = torch.nn.functional.pad(operand, (0, 0, 0, tail))[:, rows]
            reference = torch.einsum('hrd,rkd->hrk', selected_operand.double(), shared16.double())
            magnitude = torch.einsum('hrd,rkd->hrk', selected_operand.double().abs(), shared16.double().abs())
            reference, magnitude = reference.cpu(), magnitude.cpu()
            sampled = {'native': expected[:, rows].cpu(), 'candidate': actual[:, rows].cpu()}
            accuracy = {name: assess(reference, output, magnitude, rows) for name, output in sampled.items()}
            padded_zeros = {'native': not bool(expected[:, tokens:].ne(0).any()),
                            'candidate': not bool(actual[:, tokens:].ne(0).any())}
            proof = args.output / f'T{tokens}-{operation}-proof.safetensors'
            save_file({name: tensor.contiguous() for name, tensor in {'operand16': operand.cpu().contiguous(), 'shared16': shared.cpu().contiguous(),
                       'selected_operand16': selected_operand.cpu().contiguous(), 'selected_shared16': shared16.cpu().contiguous(),
                       'reference64': reference, 'sum_absolute_products64': magnitude,
                       'native16_selected': sampled['native'], 'candidate16_selected': sampled['candidate'],
                       'native16_padded': expected[:, tokens:].cpu(), 'candidate16_padded': actual[:, tokens:].cpu()}.items()}, str(proof))
            comparisons = error(expected, actual)
            del positions, key_indices, valid, selected_operand, shared16, reference, magnitude, sampled, expected, actual
            measurements = []
            for block in range(3):
                for name, function in (('native', native), ('candidate', candidate), ('candidate', candidate), ('native', native)):
                    duration, output = timed(function)
                    measurements.append({'block': block, 'implementation': name, 'complete_ms': duration})
                    del output
                medians = {name: statistics.median(row['complete_ms'] for row in measurements
                                                    if row['implementation'] == name) for name in ('native', 'candidate')}
                if block == 0 and medians['candidate'] > 1.2 * medians['native']:
                    break
            qualified = all(result['passes_prespecified_component_budget'] for result in accuracy.values()) and all(padded_zeros.values())
            report['operations'].append({'tokens': tokens, 'operation': operation, 'fixture': str(directory),
                'operand_stride': list(operand.stride()), 'shared_stride': list(shared.stride()),
                'output_shape': list(required_shape), 'rows': rows, 'full_reduction_features': 256,
                'sampled_FP64_accuracy': accuracy, 'all_padded_query_rows_zero': padded_zeros,
                'passes_all_numerical_gates': qualified, 'comparisons': comparisons,
                'proof_path': str(proof), 'proof_sha256': sha(proof), 'measurements': measurements,
                'median_complete_ms': medians, 'component_speedup': medians['native'] / medians['candidate'],
                'early_stop_slower': medians['candidate'] > 1.2 * medians['native'],
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'limits': plan['qualification_scope']})
            with (args.output / 'component-readout.json').open('w') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
            print(json.dumps({'tokens': tokens, 'operation': operation, 'numerically_qualified': qualified,
                              'speedup': medians['native'] / medians['candidate']}), flush=True)
            if time.monotonic() - began > 100:
                raise TimeoutError('Bounded component budget exceeded')
        del tensors, query, key, value, incoming, cpu, operand, shared
        torch.cuda.empty_cache()
    report['elapsed_seconds'] = time.monotonic() - began
    with (args.output / 'component-readout.json').open('w') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
