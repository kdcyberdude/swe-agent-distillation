"""Default-off complete local backward screen on the selected pointer path.

The forward and incoming gradients use retained real training inputs. References
use the actual selected path's represented P16/dS16, including BF16 head and
GQA boundaries. This component does not load a model or qualify training.
"""
import argparse
import hashlib
import importlib.util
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


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compact_backward(module, ctx, incoming):
    from window_attention import packed_gradient
    query, key, value, probability32 = ctx.saved_tensors
    tokens = query.shape[-2]
    gradient = incoming.transpose(1, 2)
    value_heads = module.kv_gradient(probability32, gradient[0], tokens, False)
    probability_gradient = packed_gradient(gradient, value)
    score_gradient = module.compact_backward(probability32, probability_gradient.contiguous(), tokens)
    query_gradient = module.query_gradient(score_gradient, key, tokens)
    key_heads = module.kv_gradient(score_gradient, query[0], tokens, True)
    return (query_gradient, key_heads.reshape(1, 1, 8, tokens, 256).sum(2),
            value_heads.reshape(1, 1, 8, tokens, 256).sum(2), None)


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
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'decision': plan['decision']}))
        return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['uuid']:
        raise ValueError('Exactly the selected lease UUID must be visible')
    import torch
    from safetensors.torch import load_file, save_file
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    from contraction_probe import error, timed
    from contraction_accuracy_probe import assess
    from window_attention import WindowForward, packed_gradient
    import window_softmax
    import window_vjp
    from e2b_compact_attention_cuda_resume_20261008 import load_library
    sum_math = load(HERE / 'e2b-packed-kv-grad-cuda-resume-20261008-probe.py', '_frozen_KV_GQA_math')
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    module = load_library()
    native_softmax = load(plan['native_libraries']['e2b_window_softmax'], 'e2b_window_softmax')
    native_vjp = load(plan['native_libraries']['e2b_window_vjp'], 'e2b_window_vjp')
    window_softmax.extension = lambda: native_softmax
    window_vjp.extension = lambda: native_vjp
    args.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    report = {'schema': 'e2b_compact_complete_backward_component_v1', 'plan_sha256': sha(args.plan),
              'source_sha256': plan['source_sha256'], 'cases': [], 'scope': plan['qualification_scope'],
              'numerical_budget': plan['numerical_budget']}

    class Context:
        pointer_av = packed_av = packed_vjp = packed_dp = True
        def save_for_backward(self, *values):
            self.saved_tensors = values

    for fixture in plan['fixtures']:
        directory = Path(fixture['directory'])
        cpu = load_file(str(directory / 'local.safetensors'))
        metadata = json.loads((directory / 'local.json').read_text())
        values = {}
        for name in ('query', 'key', 'value'):
            values[name] = torch.empty_strided(cpu[name].shape, metadata['strides'][name],
                                               device='cuda', dtype=cpu[name].dtype)
            values[name].copy_(cpu[name])
        query, key, value = (values[name] for name in ('query', 'key', 'value'))
        tokens = query.shape[-2]
        if tokens != fixture['tokens'] or metadata['sliding_window'] != 512:
            raise ValueError('Retained attention geometry changed')
        incoming = cpu['upstream_gradient'].to('cuda')
        mask = cpu['mask'].to('cuda')
        if not all(bool(torch.isfinite(tensor).all()) for tensor in (query, key, value, incoming)):
            raise ValueError('Nonfinite represented attention operand')
        ctx = Context()
        output = WindowForward.compute(ctx, query, key, value, mask, dense_output=True)
        native = lambda: WindowForward.backward(ctx, incoming)
        candidate = lambda: compact_backward(module, ctx, incoming)
        _, expected = timed(native)
        _, actual = timed(candidate)
        comparisons = {name: error(left, right) for name, left, right in
                       zip(('query', 'key', 'value'), expected[:3], actual[:3])}
        probability32 = ctx.saved_tensors[3]
        gradient = incoming.transpose(1, 2)
        dp = packed_gradient(gradient, value).contiguous()
        ds, halo = native_vjp.backward_packed_halo(probability32, dp, tokens)
        compact = module.compact_backward(probability32, dp, tokens)
        compact_score_check = error(halo, compact)
        if not compact_score_check['raw_bytes_exact']:
            raise ValueError('Removing dense VJP emission changed compact dS bytes')
        del dp, halo
        p16 = native_softmax.unpack_half(probability32, tokens)
        offsets = torch.arange(tokens, device='cuda')[:, None] - torch.arange(tokens, device='cuda')[None]
        outside = (offsets < 0) | (offsets >= 512)
        if not all(bool(torch.isfinite(tensor).all()) and not bool(((tensor[0] != 0) & outside).any())
                   for tensor in (p16, ds)):
            raise ValueError('Native represented matrix is nonfinite or nonzero outside causal512')
        del offsets, outside
        operations = []
        declarations = {0, 1, 63, 64, 127, 511, 512, tokens - 2, tokens - 1,
                        *range(0, tokens, max(1, tokens // 32))}
        for operation, matrix, operand in (('dQ', ds[0], repeat_kv(key, 8)[0]),
                                           ('dK', ds[0], query[0]), ('dV', p16[0], gradient[0])):
            original = ((operand.transpose(-1, -2) @ matrix).transpose(-1, -2)
                        if operation == 'dK' else matrix.transpose(-1, -2) @ operand
                        if operation == 'dV' else matrix @ operand)
            proposed = (module.query_gradient(compact, key, tokens)[0] if operation == 'dQ'
                        else module.kv_gradient(compact if operation == 'dK' else probability32,
                                                operand, tokens, operation == 'dK'))
            difference = (original.float() - proposed.float()).abs().flatten().topk(32).indices.tolist()
            rows = declarations | {index // 256 % tokens for index in difference}
            original_sum = proposed_sum = None
            if operation != 'dQ':
                original_sum = original.reshape(1, 1, 8, tokens, 256).sum(2)[0, 0]
                proposed_sum = proposed.reshape(1, 1, 8, tokens, 256).sum(2)[0, 0]
                difference = (original_sum.float() - proposed_sum.float()).abs().flatten().topk(32).indices.tolist()
                rows |= {index // 256 for index in difference}
            rows = sorted(rows)
            selected = matrix[:, rows] if operation == 'dQ' else matrix[:, :, rows].transpose(-1, -2)
            reused, missing = [], list(range(len(rows)))
            reference = torch.empty((8, len(rows), 256), dtype=torch.float64)
            magnitude = torch.empty_like(reference)
            previous = fixture.get('references', {}).get(operation)
            if previous is not None:
                prior = load_file(previous['proof'])
                if torch.equal(operand.cpu().contiguous().view(torch.uint8), prior['operand16'].contiguous().view(torch.uint8)):
                    current_weights = selected.cpu()
                    positions = {row: index for index, row in enumerate(previous['rows'])}
                    for index, row in enumerate(rows):
                        old = positions.get(row)
                        if old is not None and torch.equal(current_weights[:, index].contiguous().view(torch.uint8),
                                                          prior['matrix16_columns'][:, :, old].contiguous().view(torch.uint8)):
                            reference[:, index] = prior['reference64'][:, old]
                            magnitude[:, index] = prior['sum_absolute_products64'][:, old]
                            reused.append(row)
                            missing.remove(index)
                    del current_weights
                del prior
            if missing:
                weights64 = selected[:, missing].double()
                reference[:, missing] = (weights64 @ operand.double()).cpu()
                magnitude[:, missing] = (weights64.abs() @ operand.double().abs()).cpu()
                del weights64
            sampled = {'native': original[:, rows].cpu(), 'candidate': proposed[:, rows].cpu()}
            accuracy = {name: assess(reference, tensor, magnitude, rows) for name, tensor in sampled.items()}
            proof_values = {'matrix16_selected': selected.cpu().contiguous(), 'operand16': operand.cpu().contiguous(),
                            'reference64': reference, 'sum_absolute_products64': magnitude,
                            'native16': sampled['native'], 'candidate16': sampled['candidate']}
            reductions = {}
            if operation != 'dQ':
                for name, tensor in (('native', original_sum), ('candidate', proposed_sum)):
                    heads = sampled[name].double()
                    _, common = sum_math.common_sum_accuracy(reference, tensor[rows].cpu(), rows)
                    own = sum_math.sum_accuracy(heads.sum(0), tensor[rows].cpu(), heads.abs().sum(0), rows)
                    reductions[name] = {'own_head_FP64_sum': own, 'common_contraction_FP64_sum': common}
                    proof_values[name + '_GQA16'] = tensor[rows].cpu()
                del heads, tensor
            proof = args.output / f'T{tokens}-{operation}-current-pointer-proof.safetensors'
            save_file(proof_values, str(proof))
            gate = all(item['passes_prespecified_component_budget'] for item in accuracy.values())
            gate &= all(item['passes_prespecified_component_budget'] for arm in reductions.values() for item in arm.values())
            operations.append({'operation': operation, 'rows': rows, 'sampled_FP64_accuracy': accuracy,
                               'GQA_accuracy': reductions, 'passes_numerical_gates': gate,
                               'per_head_comparison': error(original, proposed), 'proof': str(proof),
                               'proof_sha256': sha(proof), 'reference_reuse': {
                                   'rows_reused_after_exact_full_reduction_input_check': reused,
                                   'new_FP64_rows': [rows[index] for index in missing],
                                   'scope': 'Actual selected pointer-path represented P16/dS16. Reuse requires byte-identical complete incoming operand and every represented coefficient in the reused key row.'}})
            del original, proposed, original_sum, proposed_sum, selected, reference, magnitude, sampled, proof_values
        setup_peak = torch.cuda.max_memory_allocated()
        del p16, ds, compact, expected, actual, matrix, operand
        rows = []
        for block in range(3):
            for name, function in (('native', native), ('candidate', candidate), ('candidate', candidate), ('native', native)):
                torch.cuda.reset_peak_memory_stats()
                duration, gradients = timed(function)
                rows.append({'block': block, 'implementation': name, 'complete_backward_ms': duration,
                             'peak_allocated_bytes_including_common_saved_inputs': torch.cuda.max_memory_allocated()})
                del gradients
            medians = {name: statistics.median(row['complete_backward_ms'] for row in rows if row['implementation'] == name)
                       for name in ('native', 'candidate')}
            if block == 0 and medians['candidate'] > 1.2 * medians['native']:
                break
        report['cases'].append({'tokens': tokens, 'fixture': str(directory), 'operations': operations,
                               'compact_VJP_byte_check': compact_score_check, 'complete_VJP_comparisons': comparisons,
                               'incoming_gradient_stride': list(incoming.stride()), 'forward_unchanged': True,
                               'timings': rows, 'median_complete_backward_ms': medians,
                               'component_speedup': medians['native'] / medians['candidate'],
                               'all_numerical_gates_pass': all(row['passes_numerical_gates'] for row in operations),
                               'setup_and_reference_peak_allocated_bytes': setup_peak})
        (args.output / 'component-readout.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        del values, query, key, value, probability32, ctx, cpu, mask, incoming, output
        torch.cuda.empty_cache()
        if time.monotonic() - began > 150:
            raise TimeoutError('Complete backward component budget exceeded')
    report['elapsed_seconds'] = time.monotonic() - began
    (args.output / 'component-readout.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
