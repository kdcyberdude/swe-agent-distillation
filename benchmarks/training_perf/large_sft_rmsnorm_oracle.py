"""Norm probe with prospective distribution, representability and outlier gates."""
import argparse
import json
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_rmsnorm_probe as probe
except ImportError:
    import large_sft_rmsnorm_probe as probe

POLICY = {**probe.POLICY, 'max_representation_excess_over_RMS': .02,
          'significant_outlier_absolute_over_RMS': .05,
          'significant_outlier_relative': .02, 'significant_outlier_count': 0,
          'distribution_quantiles': [.5, .9, .99, 1.0]}


def metric(torch, actual, reference):
    report = probe.metric(torch, actual, reference)
    x, y = actual.double(), reference.double()
    error = (x - y).abs()
    floor = (y.to(actual.dtype).double() - y).abs()
    excess = (error - floor).clamp_min(0)
    rms = y.square().mean().sqrt()
    report['max_representation_excess_over_RMS'] = float(excess.max() / rms) if float(rms) else float(excess.max())
    report['significant_outlier_count'] = int((error > .05 * rms + .02 * y.abs()).sum())
    row_norm = y.flatten(0, -2).norm(dim=-1)
    row_error = error.flatten(0, -2).norm(dim=-1)
    relative = row_error / row_norm.clamp_min(1e-300)
    report['row_relative_L2_quantiles'] = torch.quantile(
        relative, torch.tensor(POLICY['distribution_quantiles'], dtype=relative.dtype, device=relative.device)).cpu().tolist()
    worst = error.flatten().topk(min(16, error.numel())).indices.cpu().tolist()
    report['worst_coordinates'] = [dict(index=i, actual=float(x.flatten()[i]),
        reference=float(y.flatten()[i]), error=float(error.flatten()[i]),
        representation_excess=float(excess.flatten()[i])) for i in worst]
    return report


def run(plan, output):
    assert plan['policy'] == POLICY and len(plan['captures']) == 5
    operation = FunctionType(probe.run.__code__, {**probe.__dict__, 'POLICY': POLICY, 'metric': metric}, 'run')
    operation(plan, output)
    path = output / 'result.json'
    report = json.loads(path.read_text())
    for row in report['cases']:
        checks = [row['comparisons'][key] for key in ('native_FP64', 'candidate_FP64')]
        row['outlier_gate_passed'] = all(
            m['max_representation_excess_over_RMS'] <= .02 and m['significant_outlier_count'] == 0 for m in checks)
        row['passed'] &= row['outlier_gate_passed']
    report.update(schema='large_sft_norm_operation_oracle_v2', passed=all(r['passed'] for r in report['cases']))
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=report['passed'], cases=len(report['cases']), outlier_gates=True)))
    return report['passed']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(json.loads(args.plan.read_text()), args.output) else 1)


if __name__ == '__main__':
    main()
