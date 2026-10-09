"""Stdlib-only source, row-selection and analytic-VJP preparation proof."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(x, w, incoming, epsilon):
    width = len(x)
    mean = math.fsum(v * v for v in x) / width + epsilon
    inverse = 1 / math.sqrt(mean)
    weighted = [g * a for g, a in zip(incoming, w)]
    dot = math.fsum(g * v for g, v in zip(weighted, x))
    return ([v * inverse * a for v, a in zip(x, w)],
            [inverse * (g - v * dot / (width * mean)) for g, v in zip(weighted, x)])


def selected_rows(seed, module, tokens, heads):
    count = tokens * heads
    selected = sorted(range(count), key=lambda row: (
        hashlib.sha256(f'{seed}|{module}|{row}'.encode()).digest(), row))[:min(32, count)]
    selected += [token * heads + head for token in (0, 1, tokens - 2, tokens - 1)
                 if 0 <= token < tokens for head in range(heads)]
    return sorted(set(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [46, 47]
    plan = json.loads(args.plan.read_text())
    assert not plan['dispatch_admitted'] and plan['default_off']
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    source = next(Path(p) for p in plan['source_sha256'] if p.endswith('/modeling_gemma4.py'))
    norm = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == 'Gemma4RMSNorm')
    methods = {node.name: ast.unparse(node) for node in norm.body if isinstance(node, ast.FunctionDef)}
    assert 'hidden_states.pow(2).mean(-1, keepdim=True) + self.eps' in methods['_norm']
    assert 'hidden_states * torch.pow(mean_squared, -0.5)' in methods['_norm']
    assert 'self._norm(hidden_states.float())' in methods['forward']
    assert 'normed_output = normed_output * self.weight.float()' in methods['forward']
    assert 'return normed_output.type_as(hidden_states)' in methods['forward']
    capture = next(Path(p) for p in plan['source_sha256'] if Path(p).name.endswith('preparation-v3.json'))
    expected = json.loads(capture.read_text())['module_shapes_expected']
    for case in plan['cases']:
        assert expected[case['module']] == {'last_dim': case['width'], 'with_scale': case['with_scale']}
    selection = plan['FP64_reference']['row_selection']
    row_checks = []
    for tokens, heads in ((3, 1), (3, 8), (8192, 1), (8192, 8)):
        rows = selected_rows(selection['hash_seed'], 'toy.module', tokens, heads)
        assert rows == selected_rows(selection['hash_seed'], 'toy.module', tokens, heads)
        assert len(rows) <= min(tokens * heads, 32 + 4 * heads)
        assert all(0 <= row < tokens * heads for row in rows)
        assert all(token * heads + head in rows for token in (0, tokens - 1) for head in range(heads))
        row_checks.append({'tokens': tokens, 'heads': heads, 'selected_count': len(rows)})
    derivative_checks = []
    for width, scaled in ((4, True), (256, False), (512, True), (1536, True)):
        x = [(1, -.5, 2, -3)[i % 4] for i in range(width)]
        weight = [(.5, -2, 1.25, 1)[i % 4] if scaled else 1 for i in range(width)]
        incoming = [(.125, -.25, .5, -.75)[i % 4] for i in range(width)]
        tangent = [(1, -.5, .25, -.125)[i % 4] for i in range(width)]
        _, gradient = reference(x, weight, incoming, 1e-6)
        analytic = math.fsum(g * t for g, t in zip(gradient, tangent))
        step = 1e-5
        def objective(sign):
            y, _ = reference([v + sign * step * t for v, t in zip(x, tangent)], weight, incoming, 1e-6)
            return math.fsum(v * g for v, g in zip(y, incoming))
        numerical = (objective(1) - objective(-1)) / (2 * step)
        error = abs(numerical - analytic)
        limit = 2e-8 * (1 + abs(analytic))
        assert error <= limit
        derivative_checks.append({'width': width, 'with_scale': scaled,
                                  'absolute_error': error, 'toy_check_limit': limit})
    policy = plan['prospective_accuracy_policy']
    assert (policy['BF16_ULP_multiplier'], policy['global_reference_RMS_allowance'],
            policy['row_RMSE_over_row_reference_RMS_limit']) == (1.5, 1e-6, .0045)
    assert not policy['zero_row_exemption'] and policy['row_additive_floor'] == 0
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    report = {'schema': 'e2b_native_norm_fp64_preparation_cpu_proof_v1', 'PASS': True,
              'plan_sha256': sha(args.plan), 'proof_source_sha256': sha(__file__),
              'source_pins_and_original_norm_AST_verified': True,
              'corrected_global_layer4_metadata_verified': True,
              'row_selection_checks': row_checks, 'toy_directional_derivative_checks': derivative_checks,
              'actual_fixture_or_numerical_outputs_read': False,
              'framework_imports': [], 'GPU_loads': 0,
              'wall_seconds': time.monotonic() - start,
              'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'CPU_affinity': sorted(os.sched_getaffinity(0)),
              'toy_check_is_not_native_or_candidate_numerical_qualification': True}
    assert report['wall_seconds'] <= 120 and report['peak_RSS_bytes'] <= 2 * 1024**3
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'PASS': True, 'output': str(args.output), 'wall_seconds': report['wall_seconds'],
                      'peak_RSS_bytes': report['peak_RSS_bytes']}))


if __name__ == '__main__':
    main()
