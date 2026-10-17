"""CPU coordinate comparison for closed fixed-checkpoint diagnostic arms."""
import argparse
import json
import math
from pathlib import Path

try:
    from . import large_sft_run as base
except ImportError:
    import large_sft_run as base


def coordinates(native, candidate):
    import torch
    assert native.shape == candidate.shape and native.dtype == candidate.dtype
    a, b = native.double(), candidate.double()
    assert bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
    aa, bb, dd = (float(value.square().sum()) for value in (a, b, b-a))
    rms = math.sqrt(aa/a.numel())
    opposite = a*b < 0
    return dict(numel=a.numel(), native_squared=aa, candidate_squared=bb,
        difference_squared=dd, relative_L2=math.sqrt(dd/aa) if aa else (0.0 if dd == 0 else None),
        maximum_absolute_difference=float((b-a).abs().max()),
        changed_coordinates=int((a != b).sum()), opposite_signs=int(opposite.sum()),
        opposite_signs_with_native_below_0_001_RMS=int((opposite & (a.abs() < rms*1e-3)).sum()),
        significant_difference_count=int(((b-a).abs() > 0.05*rms + 0.02*a.abs()).sum()))


def aggregate(rows):
    keys = ('numel', 'native_squared', 'candidate_squared', 'difference_squared',
            'changed_coordinates', 'opposite_signs', 'opposite_signs_with_native_below_0_001_RMS',
            'significant_difference_count')
    result = {key:sum(row[key] for row in rows) for key in keys}
    result['relative_L2'] = math.sqrt(result['difference_squared']/result['native_squared']) if result['native_squared'] else None
    result['maximum_absolute_difference'] = max(row['maximum_absolute_difference'] for row in rows)
    result['parameters_above_relative_L2'] = {str(cut):sum(row['relative_L2'] is None or row['relative_L2'] > cut for row in rows) for cut in (0.01,0.02,0.05)}
    return result


def load_job(job, arm):
    receipt, queue, launch = (base.read(job/name) for name in ('receipt.json','job.json','launch.json'))
    assert receipt['exit_code'] == 0 and launch['job_sha256'] == base.sha(job/'job.json')
    assert queue['source_sha256'] == launch['source_sha256']
    for path, digest in queue['source_sha256'].items():
        assert base.sha(job/'sources'/digest) == digest
    plan_path = Path(queue['command'][queue['command'].index('--plan')+1])
    plan = base.read(job/'sources'/queue['source_sha256'][str(plan_path)])
    assert plan['attention'] == arm and plan['mode'] == 'same_state_diagnostic'
    assert base.read(job/'worker/launch.json')['plan_sha256'] == queue['source_sha256'][str(plan_path)]
    summary = base.read(job/'worker/summary.json')
    assert summary['passed'] and summary['warmup_optimizer_updates'] == 0 and not summary['energy_capture_error']
    records = []
    for rank in range(6):
        path = job/f'worker/diagnostics/rank{rank}.diagnostic-summary.json'
        record = base.read(path)
        initial = base.read(job/f'worker/diagnostics/rank{rank}.initial-diagnostic.json')
        result = base.read(job/f'worker/rank{rank}.result.json')
        assert result['cleanup_complete'] and result['optimizer_steps'] == 0 and len(result['rows']) == 1
        assert result['attention_calls']['backward'] == {'local':50, 'global':10}
        assert record['optimizer_steps'] == record['measured_updates'] == 0
        assert record['seed'] == 7 and record['rng_unchanged'] and record['rng_before'] == record['rng_after']
        assert record['initial_adapter_sha256'] == record['final_adapter_sha256'] == plan['diagnostic_initial_adapter_sha256']
        assert initial['initial_adapter_match'] and initial['source_sha256'] == plan['source_sha256']
        for capture in record['gradients'].values():
            assert capture['parameter_count'] == 220 and base.sha(capture['path']) == capture['sha256']
        records.append(dict(summary=record, initial=initial))
    return dict(job=str(job), plan=plan, ranks=records, receipt_sha256=base.sha(job/'receipt.json'))


def analyze(native, candidate):
    import torch
    from safetensors import safe_open
    assert native['plan']['diagnostic_restart'] == candidate['plan']['diagnostic_restart']
    assert native['plan']['source_sha256'] == candidate['plan']['source_sha256']
    fields = ('initial_adapter_sha256','input_ids_sha256','fixture_sha256','loss_start',
              'target_tokens','global_target_tokens','CPU_RNG_sha256','CUDA_RNG_sha256')
    comparisons = []
    for rank in range(6):
        n, c = native['ranks'][rank], candidate['ranks'][rank]
        assert all(n['initial'][key] == c['initial'][key] for key in fields)
        assert n['summary']['row']['global_loss_contribution'] == c['summary']['row']['global_loss_contribution']
        for stage in ('local','reduced') if rank == 0 else ('local',):
            paths = [record['summary']['gradients'][stage]['path'] for record in (n,c)]
            with safe_open(paths[0], framework='pt') as a, safe_open(paths[1], framework='pt') as b:
                assert sorted(a.keys()) == sorted(b.keys()) and len(a.keys()) == 220
                rows = [dict(name=name, **coordinates(a.get_tensor(name), b.get_tensor(name))) for name in sorted(a.keys())]
            comparisons.append(dict(rank=rank, stage=stage, aggregate=aggregate(rows), parameters=rows))
    restart = native['plan']['diagnostic_restart']
    archive = Path(native['job'])/'sources'
    metadata = base.read(archive/restart['metadata_sha256'])
    reduced = [record['ranks'][0]['summary']['gradients']['reduced']['path'] for record in (native,candidate)]
    norms = [record['ranks'][0]['summary']['row']['adapter_grad_norm'] for record in (native,candidate)]
    adam_rows = []
    with safe_open(str(archive/restart['payload_sha256']), framework='pt') as state, safe_open(reduced[0], framework='pt') as a, safe_open(reduced[1], framework='pt') as b:
        for index, name in enumerate(metadata['parameter_names']):
            initial = state.get_tensor(f'parameter_{index}')
            next_parameters = []
            for gradients, norm in zip((a,b), norms):
                parameter = torch.nn.Parameter(initial.clone())
                parameter.grad = gradients.get_tensor(name).clone()
                parameter.grad.mul_(min(1.0,1.0/norm))
                optimizer = torch.optim.AdamW([parameter], lr=1e-5, foreach=True)
                optimizer.state[parameter] = {key:state.get_tensor(f'optimizer_{index}_{key}').clone() for key in ('step','exp_avg','exp_avg_sq')}
                assert int(optimizer.state[parameter]['step']) == 3
                optimizer.step()
                next_parameters.append(parameter.detach())
            row = coordinates(*next_parameters)
            row['native_changed_from_checkpoint'] = int((next_parameters[0] != initial).sum())
            row['candidate_changed_from_checkpoint'] = int((next_parameters[1] != initial).sum())
            row['parameter_changes'] = coordinates(*(parameter.float()-initial.float() for parameter in next_parameters))
            adam_rows.append(dict(name=name, **row))
    return dict(schema='large_sft_same_state_coordinate_readout_v1',
        native_job=native['job'], candidate_job=candidate['job'],
        native_receipt_sha256=native['receipt_sha256'], candidate_receipt_sha256=candidate['receipt_sha256'],
        common_restart=restart, matching_forward_losses=True,
        reduced_gradient_norms=norms, reduced_norm_relative_difference=abs(norms[1]-norms[0])/norms[0],
        coordinate_comparisons=comparisons,
        CPU_Adam_prediction=dict(scope='CPU PyTorch foreach AdamW from identical native update3 BF16 parameters and Adam moments, arm-specific original clipping. Diagnostic prediction only; not a CUDA update or qualification.',
            torch_version=torch.__version__, aggregate=aggregate(adam_rows),
            parameter_change_aggregate=aggregate([row['parameter_changes'] for row in adam_rows]), parameters=adam_rows),
        original_trajectory_gate_unchanged=True, numerical_qualified=False, training_quality_qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    result = analyze(load_job(args.native, 'native'), load_job(args.candidate, 'joined_pack256'))
    result['readout_source_sha256'] = base.sha(__file__)
    base.write(args.output, result)
    print(json.dumps(dict(norms=result['reduced_gradient_norms'], norm_delta=result['reduced_norm_relative_difference'],
        coordinates=[dict(rank=r['rank'],stage=r['stage'],**r['aggregate']) for r in result['coordinate_comparisons']],
        predicted_Adam=result['CPU_Adam_prediction']['aggregate'])))


if __name__ == '__main__':
    main()
