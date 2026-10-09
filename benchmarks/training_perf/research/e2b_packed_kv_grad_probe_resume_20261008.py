"""Bounded actual-operand dK/dV numerical and complete-cost component screen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for name, expected in plan['source_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Pinned source/input changed: ' + name)
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'decision': plan['decision']}))
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['uuid']:
        raise ValueError('Exact selected lease UUID required')
    import torch
    from safetensors.torch import load_file, save_file
    from contraction_probe import real_case, error, timed
    from contraction_accuracy_probe import assess
    from e2b_packed_kv_grad_resume_20261008 import packed_gradient
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    report = {'schema': 'e2b_packed_kv_gradient_component_v1', 'decision': plan['decision'],
              'predeclared_budget': plan['numerical_budget'], 'source_sha256': plan['source_sha256'],
              'GPU': torch.cuda.get_device_name(0), 'operations': [],
              'scope': 'Actual retained native BF16 operands; native and candidate per-head outputs against sampled FP64; no whole-training or quality claim.'}
    for fixture in plan['fixtures']:
        case = real_case(Path(fixture))
        cpu = load_file(str(Path(fixture) / 'local.safetensors'))
        query = torch.empty_strided(cpu['query'].shape, case['metadata']['strides']['query'],
                                   device='cuda', dtype=cpu['query'].dtype)
        query.copy_(cpu['query'])
        query = query[0]
        incoming = cpu['upstream_gradient'].to('cuda').transpose(1, 2)[0]
        tokens = case['tokens']
        declared_rows = {0, 1, 63, 64, 127, 511, 512, tokens - 2, tokens - 1,
                         *range(0, tokens, max(1, tokens // 32))}
        for operation, matrix, operand in (('dK', case['dQ'][0], query), ('dV', case['AV'][0], incoming)):
            if not bool(torch.isfinite(matrix).all() and torch.isfinite(operand).all()):
                raise ValueError('Nonfinite represented operands')
            outside = torch.arange(tokens, device='cuda')[:, None] - torch.arange(tokens, device='cuda')[None]
            outside = (outside < 0) | (outside >= 512)
            if bool(matrix[:, outside].ne(0).any()):
                raise ValueError('Native matrix has nonzero products outside declared causal512 band')
            del outside
            native = (lambda: (operand.transpose(-1, -2) @ matrix).transpose(-1, -2)
                      if operation == 'dK' else matrix.transpose(-1, -2) @ operand)
            candidate = lambda: packed_gradient(matrix, operand, operation=operation)
            _, expected = timed(native); _, actual = timed(candidate)
            disagreement = (actual.float() - expected.float()).abs().flatten()
            worst = disagreement.topk(32).indices.tolist()
            rows = sorted(declared_rows | {int(index // 256 % tokens) for index in worst})
            del disagreement
            selected_weights = matrix[:, :, rows].transpose(-1, -2).double()
            reference = selected_weights @ operand.double()
            magnitude = selected_weights.abs() @ operand.double().abs()
            accuracy = {name: assess(reference.cpu(), output[:, rows].cpu(), magnitude.cpu(), rows)
                        for name, output in (('native', expected), ('candidate', actual))}
            proof = args.output / f'T{tokens}-{operation}-proof.safetensors'
            save_file({'matrix16_columns': matrix[:, :, rows].cpu().contiguous(),
                       'operand16': operand.cpu().contiguous(), 'reference64': reference.cpu(),
                       'sum_absolute_products64': magnitude.cpu(), 'native16_selected': expected[:, rows].cpu(),
                       'candidate16_selected': actual[:, rows].cpu()}, str(proof))
            comparisons = {'per_head': error(expected, actual),
                           'after_original_GQA_head_sum': error(expected.sum(0), actual.sum(0))}
            del reference, magnitude, selected_weights, expected, actual
            measurements = []
            for block in range(3):
                for name, function in (('native', native), ('candidate', candidate), ('candidate', candidate), ('native', native)):
                    duration, output = timed(function)
                    measurements.append({'block': block, 'implementation': name, 'complete_ms': duration})
                    del output
                medians = {name: statistics.median(row['complete_ms'] for row in measurements if row['implementation'] == name)
                           for name in ('native', 'candidate')}
                if block == 0 and medians['candidate'] > 1.2 * medians['native']:
                    break
            report['operations'].append({'tokens': tokens, 'operation': operation, 'fixture': fixture,
                'incoming_operand_stride': list(operand.stride()), 'matrix_stride': list(matrix.stride()),
                'rows': rows, 'comparisons': comparisons, 'sampled_FP64_accuracy': accuracy,
                'proof_path': str(proof), 'proof_sha256': sha(proof), 'measurements': measurements,
                'median_complete_ms': medians, 'component_speedup': medians['native'] / medians['candidate'],
                'early_stop_slower': medians['candidate'] > 1.2 * medians['native'],
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'limits': 'Complete extraction/materialization/matmul costs included; inputs retain dense P/dS. Query uses captured original stride. Serialized incoming-gradient values are retained, but its original live stride is unavailable. Sampled reference covers complete original reduction. No saved dense matrices are removed from full training.'})
            with (args.output / 'component-readout.json').open('w') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
            if time.monotonic() - began > 150:
                raise TimeoutError('Bounded component budget exceeded')
        del case, cpu, query, incoming
        torch.cuda.empty_cache()
    report['elapsed_seconds'] = time.monotonic() - began
    with (args.output / 'component-readout.json').open('w') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({'status': 'component_screen_complete', 'operations': [
        {key: row[key] for key in ('tokens', 'operation', 'component_speedup', 'median_complete_ms')}
        for row in report['operations']]}))


if __name__ == '__main__':
    main()
