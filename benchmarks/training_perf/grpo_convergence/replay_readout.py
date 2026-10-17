"""Locate learner differences on common operands; this is not a precision oracle."""
import argparse
import json
from pathlib import Path

from protocol import write


def compare(control, candidate):
    import torch
    from safetensors.torch import load_file
    left, right = [json.loads((directory / 'result.json').read_text()) for directory in (control, candidate)]
    if not all(row['passed'] and row['closed'] for row in (left, right)):
        raise ValueError('Both learner replays must close successfully')
    if left['replay_sources'] != right['replay_sources']:
        raise ValueError('Learner replay operands/adapter changed')
    a, b = [load_file(str(directory / 'replay-gradients.safetensors')) for directory in (control, candidate)]
    if a.keys() != b.keys():
        raise ValueError('Active learner gradient inventory changed')
    rows = []
    norm_a = norm_b = error = dot = 0.
    for name in a:
        x, y = a[name].double(), b[name].double()
        if not bool(torch.isfinite(y).all()) or x.shape != y.shape:
            raise ValueError('Nonfinite or changed learner gradient: ' + name)
        reference = float(x.square().sum()); candidate_norm = float(y.square().sum())
        squared_error = float((y-x).square().sum())
        norm_a += reference; norm_b += candidate_norm; error += squared_error; dot += float((x*y).sum())
        rows.append(dict(name=name, reference_norm=reference**.5,
            relative_l2=(squared_error/max(reference, 1e-30))**.5,
            peak_normalized_error=float((y-x).abs().max())/max(float(x.abs().max()), 1e-30)))
    global_error = (error/max(norm_a, 1e-30))**.5
    cosine = dot/max((norm_a*norm_b)**.5, 1e-30)
    forward = []
    x, y = [load_file(str(directory / 'replay-logps.safetensors')) for directory in (control, candidate)]
    for index in range(2):
        mask = x[f'mask{index}'].bool()
        if not torch.equal(mask, y[f'mask{index}'].bool()):
            raise ValueError('Learner forward masks changed')
        difference = (y[f'logps{index}']-x[f'logps{index}'])[mask].float()
        forward.append(dict(active_tokens=int(mask.sum()), mean_absolute=float(difference.abs().mean()),
            maximum_absolute=float(difference.abs().max()), rms=float(difference.square().mean().sqrt()),
            absolute_error_percentiles=torch.quantile(difference.abs(), torch.tensor([.5,.9,.99])).tolist()))
    # Pre-evaluation diagnostic thresholds. Larger differences require locating
    # their cause; only same-input high-precision operation checks prove accuracy.
    significant = [row for row in rows if row['reference_norm'] >= .01*norm_a**.5]
    return dict(scope='Common-input framework/learner comparison; baseline gradients are not a higher-precision oracle',
        control_arm=left['arm'], candidate_arm=right['arm'],
        common_operands=True, global_gradient_relative_l2=global_error, gradient_cosine=cosine,
        selected_action_logps=forward,
        diagnostic_policy=dict(global_relative_l2=.05, significant_tensor_relative_l2=.10, minimum_cosine=.99),
        requires_diagnosis=global_error > .05 or cosine < .99 or any(row['relative_l2'] > .10 for row in significant),
        losses=dict(control=left['replay_losses'], candidate=right['replay_losses']),
        tensors=sorted(rows, key=lambda row: row['relative_l2'], reverse=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.control, args.candidate))
