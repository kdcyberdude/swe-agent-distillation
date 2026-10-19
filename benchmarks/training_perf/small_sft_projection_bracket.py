"""Native7 / frozen-projector-cache7 / native7 with unchanged admission screens."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import small_sft_residual_rms_model_probe as controls


UPDATES = 7
FLOOR_SECONDS = .037289


def read(path):
    return json.loads(path.read_text())


def inspect(folder, cached):
    # RMS fusion is disabled in both cohorts; reuse the passed native inspector.
    report = controls.inspect_model(folder, fused=False)
    source = read(folder/'result.json')
    initial = [row['initial_adapter_sha256'] for row in source['per_rank']]
    assert len(initial) == 6 and len(set(initial)) == 1
    report['initial_adapter_sha256'] = initial[0]
    if cached:
        for rank in range(6):
            mlp = read(folder/f'rank{rank}.runner-complete.json')['mlp_replay']
            output, roots, projections = (mlp[key] for key in ('late_sparse_outputs', 'late_sparse_roots', 'projection_cache'))
            assert output['bytes'] == output['logical_bytes'] == roots['bytes'] == projections['bytes'] == 0
            assert output['saved'] == output['reused'] == roots['saved'] == roots['reused'] == 20*(UPDATES+1)
            assert roots['restored'] and projections['restored']
            assert projections['selected_modules'] == 100
            assert projections['saved'] == projections['reused'] == 100*(UPDATES+1)
            assert projections['backwards'] == projections['expected_backwards'] == 100*(UPDATES+1)
            assert projections['peak_bytes'] == projections['planned_peak_bytes']
            report['ranks'][rank]['projection_cache'] = projections
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compressible-extension', type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    cohorts = []
    for name, cached in (('before', False), ('candidate', True), ('after', False)):
        if name == 'after' and cohorts[0]['mean_update_seconds']-cohorts[1]['mean_update_seconds'] < FLOOR_SECONDS:
            break
        folder = output/name
        worker = 'small_sft_projection_cache_run.py' if cached else 'small_sft_residual_rms_model_run.py'
        command = [str(root/'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
            str(Path(__file__).with_name(worker)), '--output', str(folder), '--candidate', 'optimized',
            '--attention-cache', '--resident-cache', '--repeats', str(UPDATES),
            '--compressible-extension', str(args.compressible_extension)]
        with (output/(name+'.stdout')).open('x') as stdout, (output/(name+'.stderr')).open('x') as stderr:
            process = subprocess.run(command, stdout=stdout, stderr=stderr, cwd=root, timeout=210,
                env=dict(os.environ, PYTHONPATH=str(Path(__file__).parent)+os.pathsep+str(root)))
        assert process.returncode == 0, (name, process.returncode)
        cohort = inspect(folder, cached)
        cohort['name'] = name
        cohorts.append(cohort)
        (output/(name+'.summary.json')).write_text(json.dumps(cohort, indent=2)+'\n')
    assert all(row['matched'] == cohorts[0]['matched'] and row['initial_adapter_sha256'] == cohorts[0]['initial_adapter_sha256'] for row in cohorts)
    comparisons = []
    for row in cohorts[1:]:
        delta = max(abs(a-b)/max(abs(a), 1e-30) for x, y in zip(cohorts[0]['ranks'], row['ranks'])
                    for a, b in zip(x['gradient_norms'], y['gradient_norms']))
        comparisons.append(dict(cohort=row['name'], max_gradient_norm_relative_delta=delta,
            original_five_percent_trajectory_screen=delta <= .05,
            exact_state_tensors=sum(value == row['state_hashes'][key] for key, value in cohorts[0]['state_hashes'].items())))
    saving = min(row['mean_update_seconds'] for row in cohorts if row['name'] != 'candidate')-cohorts[1]['mean_update_seconds']
    eligible = len(cohorts) == 3 and saving >= FLOOR_SECONDS and all(row['original_five_percent_trajectory_screen'] for row in comparisons)
    assert sum(path.stat().st_size for path in output.rglob('*') if path.is_file()) < 2**30
    (output/'result.json').write_text(json.dumps(dict(passed=True, eligible=eligible, cohorts=cohorts,
        conservative_saving_seconds=saving, comparisons=comparisons,
        scope='Fresh complete-model7-update native/candidate/native bracket, original37.289ms floor and5percent normtrajectory screens. '
              'Preserve state diagnostics separately; cross-native repeatability is measured, not assumed. '
              'No new sustained600/all10windows, heldoutquality or equivalentquality job proof.'), indent=2)+'\n')
