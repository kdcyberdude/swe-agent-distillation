"""Compare retained first-update gradients; no GPU/model rerun or new binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


LIMITS = dict(relative_L2=.02, max_error_over_reference_peak=.20)


def read(path):
    return json.loads(path.read_text())


def initialization(result):
    rows = result['per_rank']
    assert [row['rank'] for row in rows] == list(range(6))
    initial = {row['initial_adapter_sha256'] for row in rows}
    names = rows[0]['parameter_names']
    assert len(initial) == 1 and len(names) == 100
    assert all(row['parameter_names'] == names for row in rows)
    return dict(initial_adapter_sha256=initial.pop(), parameter_names=names)


def compare(torch, reference, actual):
    assert reference.shape == actual.shape and reference.dtype == actual.dtype
    ref, value = reference.double().flatten(), actual.double().flatten()
    assert torch.isfinite(ref).all() and torch.isfinite(value).all()
    error = (value-ref).abs()
    error2 = float(error.square().sum())
    ref2 = float(ref.square().sum())
    peak = float(ref.abs().max())
    maximum = float(error.max())
    relative = (error2/max(ref2, 1e-300))**.5
    scaled = maximum/max(peak, 1e-300)
    worst = int(error.argmax())
    significant = ref.abs() >= peak*.01 if peak else torch.zeros_like(ref, dtype=torch.bool)
    return dict(relative_L2=relative, max_error_over_reference_peak=scaled,
                passed=relative <= LIMITS['relative_L2'] and scaled <= LIMITS['max_error_over_reference_peak'],
                coordinates=ref.numel(), different=int(error.count_nonzero()),
                reference_squared_L2=ref2, error_squared_L2=error2,
                reference_peak=peak, max_absolute_error=maximum,
                error_over_peak_quantiles=(torch.quantile(error, torch.tensor([.5, .95, .99, 1.], dtype=error.dtype))/max(peak, 1e-300)).tolist(),
                significant_coordinates=int(significant.count_nonzero()),
                significant_relative_error_above_20percent=int((error[significant] > ref[significant].abs()*.20).count_nonzero()),
                worst_flat_index=worst, reference_at_worst=float(ref[worst]), actual_at_worst=float(value[worst]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('native', 'candidate', 'repeat', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tests = subprocess.run(['/home/kd/.local/bin/uv', 'run', '--no-project', '--python', sys.executable,
        '--with', 'pytest', 'python', '-m', 'pytest', '-q',
        str(Path(__file__).with_name('test_small_sft_late_storage_gradients.py')),
        '--junitxml', str(args.output/'pytest.xml'), '-o', 'cache_dir='+str(args.output/'pytest-cache')],
        capture_output=True, text=True, timeout=25)
    (args.output/'tests.stdout').write_text(tests.stdout)
    (args.output/'tests.stderr').write_text(tests.stderr)
    assert tests.returncode == 0, tests.stdout+tests.stderr
    import torch
    from safetensors.torch import load_file
    assert not torch.cuda.is_initialized()
    cohorts = {}
    provenance = None
    for label in ('native', 'candidate', 'repeat'):
        folder = getattr(args, label)
        result = read(folder/'result.json')
        matched = {key: result[key] for key in ('inputs_sha256', 'checkpoint_header_sha256',
            'model_config_sha256', 'example_order', 'lora_rank', 'lora_alpha', 'precision', 'source_sha256')}
        assert result['world_size'] == 6 and result['campaign_mutations'] == 0
        matched.update(initialization(result))
        hashes = []
        for rank in range(6):
            path = folder/f'rank{rank}.gradients.safetensors'
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        assert len(set(hashes)) == 1
        if provenance is None:
            provenance = matched
        assert provenance == matched
        values = load_file(str(folder/'rank0.gradients.safetensors'), device='cpu')
        assert set(values) == {f'parameter_{i}' for i in range(100)}
        assert all(value.dtype == torch.bfloat16 and torch.isfinite(value).all() for value in values.values())
        cohorts[label] = dict(values=values, rank_file_sha256=hashes)
    comparisons = {}
    for label in ('candidate', 'repeat'):
        rows = []
        for index, name in enumerate(provenance['parameter_names']):
            key = f'parameter_{index}'
            rows.append(dict(parameter=name, **compare(torch, cohorts['native']['values'][key], cohorts[label]['values'][key])))
        reference2 = sum(row['reference_squared_L2'] for row in rows)
        error2 = sum(row['error_squared_L2'] for row in rows)
        comparisons[label] = dict(passed=all(row['passed'] for row in rows),
            relative_L2=(error2/max(reference2, 1e-300))**.5,
            failed_parameters=[row['parameter'] for row in rows if not row['passed']], rows=rows)
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, limits=LIMITS, matched=provenance, comparisons=comparisons,
        rank_file_sha256={key: row['rank_file_sha256'] for key, row in cohorts.items()},
        scope='All coordinates of100 saved first-measured-update adapter gradients, after global reduction and before clipping. '
              'First-update adapter reset/input/source provenance matched;6 replicas byte-identical within each cohort. '
              'An earlier native control supplies repeatability evidence; no new GPU run, weights, or gradient binary. '
              'Original2percentL2/20percentpeak gradient limits fixed before evaluation; no MFU or heldout-quality proof. '
              'These reduced gradients do not locate the first local divergence.')
    (args.output/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
