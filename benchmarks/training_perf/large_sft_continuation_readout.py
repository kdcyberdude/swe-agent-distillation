"""Compare closed common-state continuation endpoints using unchanged NLL limits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

try:
    from . import large_sft_capture_oracle_probe as oracle
    from . import large_sft_quality_pair as quality
    from . import large_sft_run as base
except ImportError:
    import large_sft_capture_oracle_probe as oracle
    import large_sft_quality_pair as quality
    import large_sft_run as base


def load_job(job, arm):
    require = quality.require
    job = Path(job).resolve()
    worker = job/'worker'
    evidence = {}
    def read(path):
        evidence[str(path)] = base.sha(path)
        return base.read(path)
    receipt, queue, outer = (read(job/name) for name in ('receipt.json','job.json','launch.json'))
    inner = read(worker/'launch.json')
    require(receipt.get('exit_code') == 0 and receipt.get('reason') == 'completed'
        and receipt.get('finished_utc') and not receipt.get('timed_out'), 'Successfully closed continuation required')
    planpath = queue['command'][queue['command'].index('--plan')+1]
    plan = read(job/'sources'/queue['source_sha256'][planpath])
    oracle.validate_launch_join(queue, receipt, outer, inner, plan, base.sha(job/'job.json'),
        queue['source_sha256'][planpath], worker)
    for digest in queue['source_sha256'].values():
        require(base.sha(job/'sources'/digest) == digest, 'Archived continuation source changed')
    require(plan['source_sha256'].get(str(Path(__file__).resolve())) == base.sha(__file__),
        'Continuation reader must be pinned before launch')
    policy_record = plan['continuation_policy']
    require(plan['source_sha256'].get(policy_record['path']) == policy_record['sha256'], 'Pinned prospective policy required')
    policy = read(job/'sources'/policy_record['sha256'])['fresh_continuation']
    require(policy['heldout_policy'] == quality.POLICY
        and policy['global_loss_absolute_difference_max'] == quality.TRAINING['loss_absolute_difference_max']
        and policy['preclip_norm_relative_difference_max'] == quality.TRAINING['preclip_norm_relative_difference_max'],
        'Predeclared continuation thresholds changed')
    require(plan['mode'] == 'continuation' and plan['attention'] == arm and plan['updates'] == 1
        and plan['diagnostic_seed'] == 7 and plan['diagnostic_restart']['completed_native_updates'] == 3
        and plan['operation']['learning_rate'] == 1e-5 and plan['operation']['gradient_clip'] == 1.,
        'Declared common-state step-three continuation required')
    summary = read(worker/'summary.json')
    require(summary['passed'] and summary['continuation_complete'] and summary['continuation_updates'] == 1
        and summary['optimizer_steps'] == 4 and not summary['energy_capture_error'], 'Complete controller required')
    checkpoint_metadata = read(job/'sources'/plan['diagnostic_restart']['metadata_sha256'])
    ranks, state_hashes = [], []
    for rank in range(6):
        result = read(worker/f'rank{rank}.result.json')
        initial = read(worker/f'diagnostics/rank{rank}.initial-diagnostic.json')
        record = read(worker/f'diagnostics/rank{rank}.continuation-summary.json')
        rows = read(worker/f'rank{rank}.json')
        require(result['rank'] == initial['rank'] == record['rank'] == rows['rank'] == rank
            and result['cleanup_complete'] and result['all220_LoRA_gradients']
            and result['continuation_complete'] and result['continuation_updates'] == 1
            and result['optimizer_steps'] == 4 and result['raw_gathers'] == 120
            and result['attention_calls']['backward'] == {'local':50,'global':10}
            and result['rows'] == rows['rows'] == [record['row']], 'Complete all-six original update required')
        row = record['row']
        require(not row['warmup'] and row['optimizer_step'] == 4 and row['raw_gathers'] == 120
            and row['nonzero_lora_a_gradient_count'] > 0 and row['input_tokens'] == plan['operation']['actual_tokens'][rank]
            and row['completion']['stable_trainable_tensors'] == 220 and row['completion']['full60']
            and row['gradient_sync']['parameters'] == 220 and row['gradient_sync']['world_size'] == 6
            and row['gradient_sync']['gradient_divisor'] == row['gradient_sync']['loss_world_size_scale'] == 6
            and math.isfinite(row['global_loss_contribution']) and math.isfinite(row['adapter_grad_norm'])
            and row['adapter_grad_norm'] > 0, 'Actual original loss, gradient and clipping contract required')
        require(record['continuation_complete'] and record['continuation_updates'] == 1
            and initial['initial_adapter_match'] and initial['source_sha256'] == plan['source_sha256']
            and initial['initial_adapter_sha256'] == record['initial_adapter_sha256'] == plan['diagnostic_initial_adapter_sha256']
            and record['initial_optimizer_step'] == 3 and record['final_optimizer_steps'] == [4]*220
            and record['seed'] == 7 and record['rng_unchanged']
            and record['rng_before'] == record['rng_after'] == dict(CPU=initial['CPU_RNG_sha256'],CUDA=initial['CUDA_RNG_sha256'])
            and record['final_adapter_sha256'] == result['postupdate_adapter_sha256'] != record['initial_adapter_sha256'],
            'Common adapter/Adam/RNG identity or genuine update differs')
        metadata = read(worker/f'rank{rank}.training-state.json')
        require(metadata['format'] == 'sft_local_adapter_adam_state_v1' and metadata['rank'] == rank
            and metadata['world_size'] == 6 and len(set(metadata['parameter_names'])) == 220
            and metadata['parameter_names'] == checkpoint_metadata['parameter_names']
            and len(metadata['tensors']) == 880 and all(not r['distributed'] for r in metadata['tensors'].values()),
            'Complete unsharded all220 adapter/Adam export required')
        path = worker/f'rank{rank}.training-state.safetensors'
        state_hashes.append(base.sha(path)); evidence[str(path)] = state_hashes[-1]
        ranks.append(dict(initial=initial, summary=record, result=result))
    require(len(set(state_hashes)) == 1 and len({r['summary']['restored_optimizer_sha256'] for r in ranks}) == 1,
        'Replicated initial Adam and final training states must match across ranks')
    import torch
    from safetensors import safe_open
    adapter_digest = hashlib.sha256()
    with safe_open(str(worker/'rank0.training-state.safetensors'), framework='pt', device='cpu') as state:
        for index in range(220):
            parameter = state.get_tensor(f'parameter_{index}')
            adapter_digest.update(parameter.reshape(-1).view(torch.uint8).numpy().tobytes())
            require(parameter.dtype == torch.bfloat16 and bool(torch.isfinite(parameter).all())
                and int(state.get_tensor(f'optimizer_{index}_step')) == 4, 'Finite BF16 updated adapters and actual step4 required')
            for key in ('exp_avg','exp_avg_sq'):
                moment = state.get_tensor(f'optimizer_{index}_{key}')
                require(moment.dtype == parameter.dtype and moment.shape == parameter.shape
                    and bool(torch.isfinite(moment).all()), 'Finite original BF16 Adam moments required')
    require(all(r['summary']['final_adapter_sha256'] == adapter_digest.hexdigest() for r in ranks),
        'Actual saved adapter bytes differ from reported final state')
    fixture = plan['quality_fixture']
    require(plan['source_sha256'][fixture['path']] == fixture['sha256'], 'Pinned original held-out fixture required')
    heldout = read(worker/'quality.json')
    require(heldout['attention'] == 'gemma_tiled_efficient_training_v8'
        and heldout['inputs_sha256'] == fixture['sha256']
        and heldout['training_inputs_sha256'] == plan['source_sha256'][plan['inputs']], 'Unchanged native held-out scorer required')
    score = quality.aggregate_quality(heldout, read(job/'sources'/fixture['sha256']),
        read(job/'sources'/plan['source_sha256'][plan['inputs']]))
    return dict(job=str(job), plan=plan, ranks=ranks, score=score, evidence_sha256=evidence)


def compare(native, candidate):
    require = quality.require
    for field in ('source_sha256','diagnostic_restart','diagnostic_seed','inputs','quality_fixture','operation'):
        require(native['plan'][field] == candidate['plan'][field], 'Matched continuation plan differs: '+field)
    fields = ('initial_adapter_sha256','input_ids_sha256','fixture_sha256','loss_start',
        'target_tokens','global_target_tokens','loss_world_size_scale','CPU_RNG_sha256','CUDA_RNG_sha256')
    for a,b in zip(native['ranks'],candidate['ranks']):
        require(all(a['initial'][key] == b['initial'][key] for key in fields)
            and a['summary']['restored_optimizer_sha256'] == b['summary']['restored_optimizer_sha256'],
            'Actual common adapters, Adam, input, masks or RNG differ')
    losses = [math.fsum(r['summary']['row']['global_loss_contribution'] for r in arm['ranks']) for arm in (native,candidate)]
    norms = [arm['ranks'][0]['summary']['row']['adapter_grad_norm'] for arm in (native,candidate)]
    require(all(all(r['summary']['row']['adapter_grad_norm'] == norm for r in arm['ranks'])
        for arm,norm in zip((native,candidate),norms)), 'Common broadcast clipping norm differs')
    norm_delta = abs(norms[1]-norms[0])/norms[0]
    heldout = quality.paired_bootstrap(native['score']['per_repo'], candidate['score']['per_repo'])
    training_pass = abs(losses[1]-losses[0]) <= quality.TRAINING['loss_absolute_difference_max'] and norm_delta <= quality.TRAINING['preclip_norm_relative_difference_max']
    return dict(schema='large_sft_common_state_continuation_readout_v1', native_job=native['job'],candidate_job=candidate['job'],
        matched_identity_verified=True, initial_Adam_counter=3, final_Adam_counter=4, genuine_updates=1,
        global_losses=losses, preclip_norms=norms, norm_relative_difference=norm_delta,
        training_screen_passed=training_pass, heldout=heldout,
        native_nll=native['score']['nll'], candidate_nll=candidate['score']['nll'],
        bounded_continuation_passed=training_pass and heldout['passed'],
        original_three_update_gate_failure_unchanged=True, numerical_qualified=False,
        broader_training_quality_qualified=False,
        scope='One fresh matched-state GPU Adam update and unchanged common-native held-out noninferiority; requires separate operation oracle review. Not long-run convergence.',
        evidence_sha256={**native['evidence_sha256'],**candidate['evidence_sha256']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('Preserve previous comparison')
    report = compare(load_job(args.native,'native'),load_job(args.candidate,'native_pack'))
    report['readout_source_sha256'] = base.sha(__file__)
    base.write(args.output,report)
    print(json.dumps({k:report[k] for k in ('matched_identity_verified','norm_relative_difference','heldout','bounded_continuation_passed')}))
    raise SystemExit(0 if report['bounded_continuation_passed'] else 1)


if __name__ == '__main__':
    main()
