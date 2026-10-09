"""Selected-row FP64 reference on captured represented operands; CPU only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np

from sft31_attention_tail_audit_v1 import tensor, values


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 ** 2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False); stream.write('\n')


def rounding(reference):
    # Exact power-of-two grid scaling avoids FP64->FP32 double rounding.
    exponent = np.frexp(np.abs(reference))[1]
    spacing = np.ldexp(np.ones_like(reference), np.maximum(exponent - 8, -133))
    rounded = np.copysign(np.rint(np.abs(reference) / spacing) * spacing, reference)
    bits = (rounded.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    spacing = np.ldexp(np.ones_like(reference), np.maximum(np.frexp(np.abs(rounded))[1] - 8, -133))
    return rounded, bits, spacing


def metrics(reference, actual, rows, heads, policy):
    rounded, bits, spacing = rounding(reference)
    delta = np.abs(actual - reference)
    rms = math.sqrt(float(np.mean(reference ** 2)))
    budget = policy['bf16_ulp_multiplier'] * spacing + policy['global_rms_allowance'] * rms
    failures = delta > budget
    row_rms = np.sqrt(np.mean(reference ** 2, axis=-1))
    row_error = np.sqrt(np.mean((actual - reference) ** 2, axis=-1))
    row_failures = row_error > policy['row_rmse_multiplier'] * row_rms
    ratio = np.divide(row_error, row_rms, out=np.zeros_like(row_error), where=row_rms != 0)
    significant = delta > policy['global_rms_allowance'] * rms
    coordinates = []
    for h, r, d in np.argwhere(failures)[:32]:
        coordinates.append({'head': heads[h], 'token': rows[r], 'dim': int(d),
            'reference': float(reference[h, r, d]), 'actual': float(actual[h, r, d]),
            'absolute_error': float(delta[h, r, d]), 'budget': float(budget[h, r, d])})
    return {'element_budget_pass': not bool(failures.any()),
        'row_budget_pass': not bool(row_failures.any()), 'element_violations': int(failures.sum()),
        'row_violations': int(row_failures.sum()), 'assessed_reference_rms': rms,
        'relative_l2': float(np.linalg.norm(actual - reference) / np.linalg.norm(reference)),
        'absolute_error_percentiles': dict(zip(('p50', 'p95', 'p99', 'max'),
            np.quantile(delta, (.5, .95, .99, 1)).tolist())),
        'max_row_rmse_over_row_rms': float(ratio.max()),
        'significant_error_count': int(significant.sum()),
        'rounding_floor_relative_l2': float(np.linalg.norm(rounded - reference) / np.linalg.norm(reference)),
        'first_32_violations': coordinates}, failures, row_failures


def evaluate(plan, case, output):
    paths = {m: Path(p) for m, p in case['arrays'].items()}
    for mode, path in paths.items():
        assert sha(path) == case['array_sha256'][mode]
    common = {key: tensor(paths['control'], 'attention.' + key) for key in ('Q', 'K', 'V', 'gO')}
    for key, array in common.items():
        assert np.array_equal(array, tensor(paths['candidate'], 'attention.' + key))
    rows, heads = case['rows'], plan['heads']
    length = case['tokens']
    reference = np.empty((len(heads), len(rows), 512), dtype=np.float64)
    legacy = np.empty_like(reference)
    forward = np.empty_like(reference)
    fsum_checks = []
    for index, head in enumerate(heads):
        q = values(common['Q'][0, head, rows])
        k, v = [values(common[key][0, head // 8]) for key in ('K', 'V')]
        go = values(common['gO'][0, rows, head])
        score = q @ k.T
        score[np.arange(length)[None, :] > np.array(rows)[:, None]] = -np.inf
        probability = np.exp(score - np.max(score, axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        dp = go @ v.T
        residual = dp - dp[np.arange(len(rows)), probability.argmax(axis=1)][:, None]
        ds = probability * (residual - np.sum(probability * residual, axis=1, keepdims=True))
        reference[index] = ds @ k
        legacy[index] = (probability * (dp - np.sum(probability * dp, axis=1, keepdims=True))) @ k
        forward[index] = probability @ v
        if head in plan['fsum_heads']:
            for selected_index in (0, len(rows) - 1):
                dim = 0 if selected_index == 0 else 511
                terms = ds[selected_index] * k[:, dim]
                accurate = math.fsum(float(x) for x in terms)
                actual = float(reference[index, selected_index, dim])
                fsum_checks.append({'head': head, 'token': rows[selected_index], 'dim': dim,
                    'fsum_of_same_FP64_dS_K': accurate, 'FP64_BLAS': actual,
                    'absolute_difference': abs(accurate - actual),
                    'conditional_dot_bound': float(8 * np.finfo(np.float64).eps * length * np.abs(terms).sum()),
                    'scope': 'Final dS*K contraction only; upstream FP64 softmax is not an exact real-arithmetic proof.'})
    report, proofs = {}, {'reference64': reference, 'legacy_reference64': legacy, 'forward64': forward,
        'heads': np.array(heads), 'rows': np.array(rows)}
    for mode, path in paths.items():
        raw = tensor(path, 'attention.gQ')[0][:, rows][heads]
        actual = values(raw)
        report[mode], failures, row_failures = metrics(reference, actual, rows, heads, plan['policy'])
        proofs[mode + '_bits16'] = np.array(raw)
        proofs[mode + '_element_failures'] = failures
        proofs[mode + '_row_failures'] = row_failures
    proof = output / f"rank{case['rank']}-selected-fp64.npz"
    with proof.open('xb') as stream:
        np.savez(stream, **proofs)
    assert all(c['absolute_difference'] <= c['conditional_dot_bound'] for c in fsum_checks)
    return {'rank': case['rank'], 'tokens': length, 'heads': heads, 'rows': rows,
        'assessed_entries': int(reference.size), 'all_token_coverage': False,
        'stable_vs_legacy_FP64_reference_max_difference': float(np.max(np.abs(reference - legacy))),
        'scope': 'FP64 ideal causal SDPA VJP on actual BF16 represented post-RoPE Q/K/V and identical BF16 gO; includes FP32 SDPA arithmetic error, excludes RoPE/norm/global-DDP/optimizer/training quality.',
        'common_operands_bytes_exact': True, 'metrics': report,
        'CPU_fsum_checks': fsum_checks, 'proof': str(proof.resolve()), 'proof_sha256': sha(proof)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic(); plan = json.loads(args.plan.read_text())
    assert plan['schema'] == 'sft31_selected_sdpa_reference_plan_v1'
    assert sorted(os.sched_getaffinity(0)) == [28, 29]
    args.output.mkdir(exist_ok=False)
    results = [evaluate(plan, case, args.output) for case in plan['cases']]
    resources = {'wall_seconds': time.monotonic() - start,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'CUDA_imported': False}
    assert resources['wall_seconds'] <= 120 and resources['peak_RSS_bytes'] <= 2 * 1024 ** 3
    report = {'schema': 'sft31_selected_sdpa_reference_readout_v1', 'plan_sha256': sha(args.plan),
        'reader_sha256': sha(__file__), 'results': results, 'resources': resources,
        'repeatability': 'UNMEASURED_IN_THIS_CPU_REFERENCE', 'training_quality': 'UNMEASURED',
        'original_full_gradient_gate_changed': False, 'no_automatic_candidate_promotion': True}
    write(args.output / 'readout.json', report)
    print(json.dumps({'output': str(args.output), 'resources': resources,
        'passes': [{m: r['metrics'][m]['element_budget_pass'] and r['metrics'][m]['row_budget_pass']
            for m in ('control', 'candidate')} for r in results]}))


if __name__ == '__main__':
    main()
