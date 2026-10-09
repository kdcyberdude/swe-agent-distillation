"""Default-off CPU reader for a matched selected/compact E2B six-update pilot.

Checks archived dispatch/runtime contracts, then reuses the repository quality
and export helpers. Original operation failures remain separate; no promotion.
"""
import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_sft_quality_pair_v2 as stats

HELPERS = {HERE / 'analyze_sft_quality_pair_v1.py': 'c0cf8454d238d2effac3463f88ac24d67de522e4b925950221b1c54468127693',
           HERE / 'analyze_sft_quality_pair_v2.py': '96bcc43ae7e56a5e9dceb0bac98820e34f0c9e8206e5f7dfee20cd26367f4344'}
ENTRY = HERE / 'e2b_compact_sft_resume_20261008.py'
ENTRY_SHA = 'c954fc4eafc4ab11051239e19153bb3ecb996ec4b90fa9ca3f5e972169d19fad'
SFT_SHA = 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746'
QUALITY_SHA = '297ce7431b6cb71df42a0423b04ea4e7ee1d6d89f5d338a7c10c74bfbba37e0b'
EXPORT_SHA = '70d1706c248155ba170896a850d659fa0fbe538bffe725d4a585bb0d8d95b71c'
NATIVE_LIBRARIES = {'e2b_window_softmax': 'adcb794918659bd528c3542fa07cb4c1a32856750a7af7ec4c8699b5be21c39b',
                    'e2b_window_vjp': '1a8ac05537b922dc78948b278d238bdbaee3b8c0e777711018568bf4b0419c87'}
IDENTITY = ('model', 'precision', 'world_size', 'lora_rank', 'lora_alpha',
    'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
    'huggingface_revision', 'torch', 'transformers', 'uuids', 'inputs_sha256',
    'input_helper_sha256', 'measurement_scope', 'assignment', 'attention',
    'softmax', 'checkpoint_cache', 'activation_storage', 'source_sha256')


def require(value, reason):
    if not value:
        raise ValueError(reason)


def near(actual, expected, reason):
    require(math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), reason)


def archived(item, path):
    digest = item['job']['source_sha256'][path]
    return stats.read(item['path'] / 'sources' / digest), digest


def admission(item, arm):
    job, launch, receipt = [item[k] for k in ('job', 'launch', 'receipt')]
    command = job['command']
    require(stats.completed(item), 'Both jobs must complete cleanly with initial/update6 quality')
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'Six reserved training GPUs required')
    require(launch['source_sha256'] == job['source_sha256'], 'Launched source closure differs')
    require(launch['command'] == receipt['command'] == [s.replace('{output}', str(item['path'] / 'worker')) for s in command], 'Executed argv differs')
    require(receipt['wall_seconds'] <= job['timeout_seconds'], 'Capture lifetime exceeded declared bound')
    require(str(ENTRY) in command and command.count(str(ENTRY)) == 1
            and command.count('--run') == 1 and stats.argument(command, 'arm') == arm, 'Wrong worker/arm/default-off dispatch')
    path = stats.argument(command, 'plan')
    plan, digest = archived(item, path)
    require(plan['dispatch_admitted'] is True, 'Preparation-only plan cannot admit a training pair')
    require(job['source_sha256'] == dict(plan['source_sha256'], **{path: digest}), 'Dispatch closure is not the archived admitted plan')
    require(plan['source_sha256'].get(str(ENTRY)) == ENTRY_SHA
            and plan['source_sha256'].get(plan['sft_worker']) == SFT_SHA
            and plan['source_sha256'].get(str(HERE / 'sft_quality_nll_v1.py')) == QUALITY_SHA
            and plan['source_sha256'].get(str(HERE.parent / 'training_state.py')) == EXPORT_SHA, 'Original entry/SFT/scorer/exporter contract changed')
    require(set(plan['native_libraries']) == set(NATIVE_LIBRARIES)
            and all(plan['source_sha256'].get(path) == NATIVE_LIBRARIES[name]
                    for name, path in plan['native_libraries'].items()), 'Preloaded native extension binaries changed')
    require(launch['uuids'] == plan['uuids'] and item['result']['uuids'] == plan['uuids'], 'Ordered runtime devices differ')
    require(plan['evaluation_budget']['quality_margin_nats_per_token'] == .01, 'Predeclared quality margin changed')
    require(stats.argument(command, 'output') == '{output}', 'Original worker output placeholder changed')
    original = [str(item['path'] / 'worker') if arg == '{output}' else arg for arg in plan['sft_arguments']]
    require(stats.argument(original, 'model') == 'e2b'
            and stats.argument(original, 'softmax') == 'window_pointer_av_4090'
            and stats.argument(original, 'checkpoint-cache') == 'mlp_window_capacity', 'Selected E2B baseline contract changed')
    witnesses = []
    for rank in range(6):
        witness = stats.read(item['path'] / f'worker/compact-runtime-rank{rank}.json')
        count = witness['backward_calls']
        require(witness['rank'] == rank and witness['arm'] == arm and witness['completed'] is True
                and witness['plan_sha256'] == digest and witness['actual_original_SFT_argv'] == original,
                'Missing original-SFT completion/argv/plan witness')
        require(type(count) is int and count >= 0 and (count > 0 if arm == 'compact' and rank in (2, 3, 4) else count == 0), 'Compact call count has wrong rank/arm coverage')
        require(bool(witness['live_layouts']) == bool(count), 'Missing live-layout witness')
        for layout in witness['live_layouts']:
            tokens = layout['tokens']
            require(7168 < tokens <= 8192 and len(layout['query_stride']) == len(layout['incoming_stride']) == 4
                    and layout['query_stride'][1:] == [256, 2048, 1]
                    and layout['incoming_stride'][1:] == [2048, 256, 1], 'Live compact query/gY layout differs')
        witnesses.append(witness)
    # The shared helper validates actual original arguments, archived examples,
    # masks, every rank/update, Adam steps and continuous state, not wrapper CLI.
    protocol_item = dict(item, job=dict(job, command=[plan['sft_worker'], *original]))
    protocol = stats.derive_protocol(protocol_item)
    require(all(protocol[k] == plan['protocol'][key] for k, key in
        (('input_tokens', 'global_input_tokens'), ('target_tokens', 'global_target_tokens')))
        and plan['protocol']['measured_updates'] == 6
        and plan['protocol']['measured_batch_indices'] == list(range(6))
        and plan['protocol']['reset_state_between_measured_batches'] is False, 'Plan/observed protocol differs')
    result = item['result']
    require(result['world_size'] == 6 and not result['diagnostic_timing']
            and result['campaign_mutations'] == 0, 'Changed worker/timing/campaign scope')
    for flag in ('model', 'attention', 'softmax', 'activation-storage', 'assignment', 'checkpoint-cache'):
        require(result[flag.replace('-', '_')] == stats.argument(original, flag), 'Result differs from actual SFT argv: ' + flag)
    require(result['source_sha256'] == SFT_SHA, 'Published original SFT source differs from admission')
    stats.verify_quality(item['quality'])
    require(item['quality'] == result['heldout_quality'], 'Published and standalone heldout quality differ')
    fixture, _ = archived(item, stats.argument(original, 'quality-inputs'))
    for quality in item['quality'].values():
        require(quality['inputs_sha256'] == protocol['heldout_inputs_sha256']
                and quality['scope'] == 'Common-native teacher-forced NLL; evaluation time/energy excluded from training loop', 'Native heldout scorer/fixture scope differs')
        require([r['rank'] for r in quality['per_rank']] == list(range(6)), 'Heldout rank coverage differs')
        records = [r for rank in quality['per_rank'] for r in rank['records']]
        require(len(records) == 48 and {r['evaluation_index'] for r in records} == set(range(48)), 'Heldout physical forwards incomplete')
        for record in records:
            index = record['evaluation_index']; example = fixture['examples'][0 if index >= 44 else index]
            require(record['rank'] == index % 6 and record['padding'] == (index >= 44)
                    and record['example_id'] == example['example_id']
                    and record['instance_id'] == example['source']['instance_id']
                    and record['repo'] == example['source']['repo'] and record['family'] == example['family']
                    and record['physical_target_tokens'] == example['target_tokens'], 'Heldout example/rank/padding identity changed')
            require(math.isfinite(record['nll_sum']) and record['target_tokens'] == (0 if index >= 44 else example['target_tokens'])
                    and record['input_tokens'] == (0 if index >= 44 else len(example['input_ids']))
                    and (index < 44 or record['nll_sum'] == 0), 'Invalid heldout metric mask/count/finite value')
        near(math.fsum(r['nll_sum'] for r in records), quality['score']['nll_sum'], 'Heldout raw sum differs')
        for key, field in (('per_repo', 'repo'), ('per_task', 'instance_id'), ('per_family', 'family')):
            groups = {}
            for record in records:
                if not record['padding']:
                    groups.setdefault(record[field], []).append(record)
            require(groups.keys() == quality['score'][key].keys(), 'Raw heldout group identities differ')
            for name, rows in groups.items():
                observed = quality['score'][key][name]
                count = sum(row['target_tokens'] for row in rows)
                require(observed['target_tokens'] == count, 'Raw heldout group denominator differs')
                near(observed['nll_sum'], math.fsum(row['nll_sum'] for row in rows), 'Raw heldout group sum differs')
                near(observed['nll'], observed['nll_sum'] / count, 'Heldout group NLL differs')
    for rank in result['per_rank']:
        for row in rank['rows']:
            require(all(math.isfinite(row[key]) and row[key] >= 0 for key in
                ('forward_seconds', 'backward_seconds', 'step_seconds', 'gradient_validation_clip_seconds', 'optimizer_seconds'))
                and row['step_seconds'] > 0 and math.isfinite(row['global_loss_contribution']), 'Nonfinite training step')
    loop = result['measured_loop']
    seconds = max(r['measured_loop_energy']['seconds'] for r in result['per_rank'])
    joules = [r['measured_loop_energy']['joules'] for r in result['per_rank']]
    near(loop['seconds'], seconds, 'Measured loop duration not rank-max raw interval')
    require(seconds > 0 and all(j is None or math.isfinite(j) and j >= 0 for j in joules), 'Invalid board-energy interval')
    raw_joules = math.fsum(joules) if all(j is not None for j in joules) else None
    require((loop['joules'] is None) == (raw_joules is None), 'Missing energy arithmetic differs')
    if raw_joules is not None:
        near(loop['joules'], raw_joules, 'Loop board joules not raw six-board sum')
    near(loop['input_tokens_per_second'], protocol['input_tokens'] / seconds, 'Loop input rate differs')
    near(loop['target_tokens_per_second'], protocol['target_tokens'] / seconds, 'Loop target rate differs')
    return plan, protocol, witnesses, stats.verify_export(item)


def analyze(control, candidate):
    for path, digest in HELPERS.items():
        require(stats.sha(path) == digest, 'Shared statistical helper changed')
    a, b = [stats.load_job(path) for path in (control, candidate)]
    pa, pb = [admission(item, arm) for item, arm in ((a, 'selected'), (b, 'compact'))]
    require(pa[:2] == pb[:2], 'Archived plan or derived original protocol differs')
    plan, protocol = pa[:2]
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(a['launch'][key] == b['launch'][key], 'Paired actual environment differs: ' + key)
    require(a['job']['source_sha256'] == b['job']['source_sha256'], 'Both arms must use the same wrapper/binaries/source closure')
    ra, rb = [item['result'] for item in (a, b)]
    require(all(k in r for k in IDENTITY for r in (ra, rb))
            and all(ra[k] == rb[k] for k in IDENTITY), 'Original model/math/runtime identity differs')
    require([r['initial_adapter_sha256'] for r in ra['per_rank']] == [r['initial_adapter_sha256'] for r in rb['per_rank']], 'Initial adapters differ')
    require(all(ra['aggregate'][i][key] == rb['aggregate'][i][key] for i in range(6) for key in
        ('batch_index', 'batch_sha256', 'input_tokens', 'target_tokens', 'useful_model_training_flops_estimate')), 'Matched useful input/objective schedule differs')
    qa, qb = [item['quality'] for item in (a, b)]
    ia, ib = [q['initial']['score']['nll'] for q in (qa, qb)]
    fa, fb = [q['update6']['score'] for q in (qa, qb)]
    bound = stats.bootstrap(fa['per_repo'], fb['per_repo'], samples=10000, seed=7)
    delta, margin = fb['nll'] - fa['nll'], .01
    point, upper = delta <= margin, bound['upper95_nats_per_token'] <= margin
    status = ('PILOT_NLL_NONINFERIORITY_SUPPORTED' if point and upper else
        'PILOT_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN' if not point else 'PILOT_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE')
    loops = [item['result']['measured_loop'] for item in (a, b)]
    def change(key):
        return 100 * (loops[1][key] / loops[0][key] - 1) if all(l[key] is not None and l[key] > 0 for l in loops) else None
    def tails(key):
        require(fa[key].keys() == fb[key].keys(), 'Heldout groups differ')
        return sorted([{'group': name, 'selected_nll': value['nll'], 'compact_nll': fb[key][name]['nll'],
            'delta_nats': fb[key][name]['nll'] - value['nll'], 'target_tokens': value['target_tokens']}
            for name, value in fa[key].items()], key=lambda row: row['delta_nats'], reverse=True)
    evidence = [Path(__file__), *HELPERS]
    for item in (a, b):
        evidence += [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
        evidence += list((item['path'] / 'worker').glob('*.json')) + list((item['path'] / 'worker').glob('*.safetensors'))
    return {'schema': 'e2b_compact_sft_readout_resume_20261008_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': status, 'control': str(control), 'candidate': str(candidate), 'automatic_promotion': False,
        'qualification': {'training': 'single-seed six-update matched pilot only',
            'operation_numerics': 'Original strict compact dQ failure remains retained and separate; this quality reader does not override it',
            'candidate': 'provisional pending root review'}, 'derived_protocol': protocol,
        'plan_decision': plan['decision'], 'runtime_witnesses': [pa[2], pb[2]], 'export_state_metadata': [pa[3], pb[3]],
        'quality_margin_nats_per_token': margin, 'initial_selected_nll': ia, 'initial_compact_nll': ib,
        'initial_score_difference_diagnostic': ib - ia, 'initial_scores_exact_equal_diagnostic': qa['initial']['score'] == qb['initial']['score'],
        'final_selected_nll': fa['nll'], 'final_compact_nll': fb['nll'], 'final_delta_nats_per_token': delta,
        'point_within_margin': point, 'one_sided_upper95_within_margin': upper, 'repo_bootstrap': bound,
        'per_repo': tails('per_repo'), 'per_task': tails('per_task'), 'per_family': tails('per_family'),
        'first_observed_equivalent_quality': stats.observed_target(ia, fa['nll'], fb['nll'], margin, *loops, candidate_initial=ib),
        'performance': {'selected': loops[0], 'compact': loops[1], 'throughput_change_pct': change('input_tokens_per_second'),
            'training_time_change_pct': change('seconds'), 'training_energy_change_pct': change('joules'),
            'joules_per_input_token': [l['joules'] / l['input_tokens'] if l['joules'] is not None else None for l in loops],
            'joules_per_target_token': [l['joules'] / l['target_tokens'] if l['joules'] is not None else None for l in loops]},
        'implementation_diagnostics': {'training_loss_max_absolute_difference': max(abs(x['loss'] - y['loss']) for x, y in zip(ra['aggregate'], rb['aggregate'])),
            'all_update_gradient_hashes_equal': all([r['gradient_sha256'] for r in x['rows'][1:]] == [r['gradient_sha256'] for r in y['rows'][1:]] for x, y in zip(ra['per_rank'], rb['per_rank'])),
            'full_adapter_file_SHA256': [stats.sha(item['path'] / 'worker/adapters.full.safetensors') for item in (a, b)],
            'scope': 'Floating-point losses, gradients and final weights are diagnostics separate from accuracy and heldout quality.'},
        'stages': [stats.stage_energy(item['result'], item['quality']) for item in (a, b)],
        'pipeline_wall_seconds': [item['receipt']['wall_seconds'] for item in (a, b)],
        'pair_pipeline_wall_seconds': sum(item['receipt']['wall_seconds'] for item in (a, b)),
        'pair_wall_within_plan_budget': sum(item['receipt']['wall_seconds'] for item in (a, b)) <= plan['evaluation_budget']['pair_wall_seconds_max'],
        'evidence_sha256': {str(path): stats.sha(path) for path in evidence},
        'limits': ['One training seed and six changing updates; no convergence or repair-quality claim.',
            'Repository bootstrap describes heldout sampling, not training-seed replication.',
            'Strict operation failure is preserved; NLL noninferiority alone cannot promote this provisional candidate.',
            'Complete pipeline board energy is unmeasured; observed-stage energy omits export/bookkeeping gaps.',
            'No DRAM/PCIe wire counter or hardware-limit conclusion from this reader.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print('{"status":"source_prepared_only","GPU_calls":0,"automatic_promotion":false}')
        sys.exit(0)
    require(args.control and args.candidate and args.output, 'Declare both jobs and an exclusive output')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    result = analyze(args.control.resolve(), args.candidate.resolve())
    stop.set(); watcher.join(timeout=1)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'RAM_cap_GiB': 2,
        'worker_timeout_seconds': 110, 'Torch_imports': 0, 'GPU_contexts': 0}
    with args.output.open('x') as stream:
        stats.json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(stats.json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))
