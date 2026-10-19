"""Original seven-update RMS bracket plus every adapter gradient's original caps."""
import json
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    output = Path(sys.argv[sys.argv.index('--output')+1])
    source = Path(__file__).with_name('small_sft_residual_rms_model_probe.py')
    runpy.run_path(str(source), run_name='__main__')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    report = json.loads((output/'result.json').read_text())
    comparisons = []
    for cohort in report['cohorts'][1:]:
        for rank in range(6):
            filename = f'rank{rank}.gradients.safetensors'
            control = load_file(str(output/'before'/filename))
            actual = load_file(str(output/cohort['name']/filename))
            if len(control) != 100 or actual.keys() != control.keys():
                raise ValueError('All100 original adapter gradients required')
            for name, reference in control.items():
                value = actual[name]
                if value.shape != reference.shape or value.dtype != reference.dtype:
                    raise ValueError('Matched adapter geometry required')
                a, b = value.double(), reference.double()
                if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                    raise ValueError('Finite original gradients required')
                difference = a-b
                error = float(difference.square().sum())
                norm = float(b.square().sum())
                maximum = float(difference.abs().max())
                peak = float(b.abs().max())
                relative = (error/norm)**.5 if norm else 0. if not error else float('inf')
                scaled = maximum/peak if peak else 0. if not maximum else float('inf')
                if relative > .02 or scaled > .20:
                    raise ValueError(f'Original adapter .02/.20 caps failed: {cohort["name"]}/{rank}/{name}')
                comparisons.append(dict(cohort=cohort['name'], rank=rank, parameter=name,
                    relative_L2=relative, max_error_over_reference_peak=scaled,
                    byte_equal=torch.equal(value.view(torch.uint8), reference.view(torch.uint8))))
    controls = [c['mean_update_seconds'] for c in report['cohorts'] if c['name'] != 'candidate']
    drift = abs(controls[0]-controls[-1])
    passed = report['eligible'] and report['conservative_saving_seconds'] > max(.037289, drift)
    (output/'qualified-screen.json').write_text(json.dumps(dict(passed=passed,
        original_model_bracket_eligible=report['eligible'], control_drift_seconds=drift,
        saving_seconds=report['conservative_saving_seconds'], adapter_comparisons=comparisons,
        scope='All100 actual common-initialization adapter gradients per rank under original caps, unchanged five-percent norm trajectory screen and complete seven-update cost bracket. No600/heldout qualification.'), indent=2, allow_nan=False)+'\n')
