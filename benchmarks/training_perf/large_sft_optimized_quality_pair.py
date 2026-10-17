"""Matched five-update endpoint quality, time and board-energy comparison."""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_readout as reader
    from . import large_sft_quality_pair as quality
except ImportError:
    import large_sft_readout as reader
    import large_sft_quality_pair as quality


def load_job(job):
    job = Path(job)
    manifest = json.loads((job/'job.json').read_text())
    launch = json.loads((job/'launch.json').read_text())
    pins = manifest['source_sha256']
    quality.require(pins.get(str(Path(__file__).resolve())) == reader.sha(__file__), 'Prelaunch endpoint reader pin required')
    plan = json.loads((job/'sources'/pins[launch['command'][3]]).read_text())
    report = reader.analyze(job)
    quality.require(report['runtime_complete'] and not report['failures'] and len(report['steps']) == 5,
        'Complete closed five-update trajectory required')
    fixture = json.loads((job/'sources'/plan['quality_fixture']['sha256']).read_text())
    training = json.loads((job/'sources'/pins[plan['inputs']]).read_text())
    heldout = json.loads((job/'worker/quality.json').read_text())
    quality.require(heldout['attention'] == 'gemma_tiled_efficient_training_v8'
        and heldout['inputs_sha256'] == plan['quality_fixture']['sha256']
        and heldout['training_inputs_sha256'] == pins[plan['inputs']], 'Common unchanged native held-out scorer required')
    score = quality.aggregate_quality(heldout, fixture, training)
    return dict(job=str(job), plan=plan, report=report, score=score)


def compare(control, candidate):
    a, b = control['plan'], candidate['plan']
    for field in ('source_sha256', 'checkpoint_identity', 'inputs', 'quality_fixture'):
        quality.require(a[field] == b[field], 'Matched five-update identity differs: '+field)
    operations = [{k:v for k,v in arm['plan']['operation'].items() if k != 'minimum_training_seconds'}
                  for arm in (control, candidate)]
    quality.require(operations[0] == operations[1] and a['updates'] == b['updates'] == 5,
        'Same objective and exactly five requested updates required')
    quality.require(len(control['report']['steps']) == len(candidate['report']['steps']) == 5,
        'Exactly five complete updates required')
    origins = [{r['original_adapter_sha256'] for r in arm['report']['ranks']} for arm in (control,candidate)]
    quality.require(origins[0] == origins[1] and len(origins[0]) == 1, 'Actual initial adapter bytes differ')
    deltas = []
    for index, (left, right) in enumerate(zip(control['report']['steps'], candidate['report']['steps']), 1):
        quality.require(left['update'] == right['update'] == index
            and left['useful_FLOPs'] == right['useful_FLOPs'], 'Genuine useful update identity differs')
        norms = [row['per_rank_gradient_norms'] for row in (left,right)]
        quality.require(all(len(values) == 6 and len(set(values)) == 1 and values[0] > 0 for values in norms),
            'Common finite positive clipping norm required')
        loss_delta = abs(right['global_loss']-left['global_loss'])
        norm_delta = abs(norms[1][0]-norms[0][0])/norms[0][0]
        nonzero = index == 1 or all(all(count > 0 for count in row['nonzero_LoRA_A_gradient_counts']) for row in (left,right))
        deltas.append(dict(update=index, loss_absolute_difference=loss_delta, norm_relative_difference=norm_delta,
            passed=loss_delta <= .02 and norm_delta <= .05 and nonzero))
    heldout = quality.paired_bootstrap(control['score']['per_repo'], candidate['score']['per_repo'])
    return dict(matched_identity_verified=True, genuine_updates=5, training_deltas=deltas,
        heldout=heldout, control_nll=control['score']['nll'], candidate_nll=candidate['score']['nll'],
        bounded_five_update_quality_passed=all(row['passed'] for row in deltas) and heldout['passed'],
        endpoints=[{key:arm['report'][key] for key in ('continuous_measured_trajectory','job_start_to_training_endpoint')}
                   for arm in (control,candidate)],
        control_job=control['job'], candidate_job=candidate['job'], broader_training_quality_qualified=False,
        scope='Same initial state, five genuine updates and native heldout44 scoring. Startup/warmup/communication included in training-endpoint time and energy; export/scoring excluded. No convergence or multiple-seed claim.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = compare(load_job(args.control),load_job(args.candidate))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(dict(bounded_five_update_quality_passed=report['bounded_five_update_quality_passed'],heldout=report['heldout']))
    raise SystemExit(0 if report['bounded_five_update_quality_passed'] else 1)


if __name__ == '__main__':
    main()
