"""Offline six-update layout quality milestone; reuse the original statistical helpers."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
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

ENTRY = HERE / 'sft31_gpu_input_layout_quality_entry_v1.py'
SHARED = HERE / 'sft31_gpu_input_layout_sft_entry_v1.py'
PLAN = HERE / 'sft31-gpu-input-layout-quality-v1-plan.json'
SFT = HERE.parents[2] / 'benchmarks/training_perf/sft.py'
PINS = {ENTRY: '60b608497183e7ebd88212527fc4af140a292b11269d887feaaef4ce277b7450',
    SHARED: '982dfb3aa410fcf40e53fab83b5f4c51f97008800554557be74a9e724128c3c5',
    PLAN: 'd7dd901067b768435beaf3efcd6e099375dbe7a7ca0b5debb405d49df472b0d1',
    HERE / 'analyze_sft_quality_pair_v1.py': stats.V1_SHA,
    HERE / 'analyze_sft_quality_pair_v2.py': '96bcc43ae7e56a5e9dceb0bac98820e34f0c9e8206e5f7dfee20cd26367f4344',
    HERE / 'sft31_gpu_input_layout_sft_pair_readout_v1.py': '3babd8d5f1012ae99a011afc4f26e6fe69384331c5b8b531238f85619f4ce195'}
REFERENCE_PREPARATION_ONLY = {'sft31_host_input_cache_static_v1.py',
    'sft31-host-input-cache-v1-static-proof.json', 'sft31-host-input-layout-v1.patch',
    'sft31-host-input-layout-v1-cpu-checks.json', 'sft31-host-input-layout-v1-admission.json'}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def shared_diagnostics():
    path = HERE / 'sft31_gpu_input_layout_sft_pair_readout_v1.py'
    spec = importlib.util.spec_from_file_location('_layout_quality_diagnostics_v1', path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def candidate_admission(item):
    job, launch, receipt, path = (item[k] for k in ('job', 'launch', 'receipt', 'path'))
    pins = job['source_sha256']
    require(all(pins.get(str(p)) == digest for p, digest in PINS.items()
        if p.name != 'sft31_gpu_input_layout_sft_pair_readout_v1.py'), 'New wrapper/statistical source pins')
    plan = stats.read(path / 'sources' / pins[str(PLAN)])
    require(plan['milestone_schema'] == 'sft31_gpu_input_layout_quality_milestone_v1'
        and plan['quality']['margin_nats_per_token'] == .01, 'Sealed six-update quality policy')
    require(all(pins.get(name) == digest for name, digest in plan['source_sha256'].items()),
            'Complete archived outer/shared/runtime/reference source closure')
    require(job['layout_mode'] == 'gpu' and job['kind'] == 'performance'
        and job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'Exclusive selected candidate')
    require((job['cpu_threads'], job['worker_threads'], job['max_ram_gib'], job['timeout_seconds'])
        == (24, 4, 208, 1200) and launch['cores'] == list(range(24)), 'Original matched quality resources')
    require(job['max_gpu_memory_mib'] == plan['cost']['max_added_GPU_memory_MiB'], 'Declared added-NVML guards')
    require(launch['source_sha256'] == pins and launch['command'] == receipt['command']
        == [v.replace('{output}', str(path / 'worker')) for v in job['command']], 'Executed candidate launch identity')
    command = launch['command']
    require(command[command.index('--') + 1:] == [str(ENTRY), '--layout', 'gpu', '--output', str(path / 'worker')],
            'Only selected sealed outer entry argv')
    actual = [v.replace('{output}', str(path / 'worker')) for v in plan['sft_argv']]
    for rank in range(6):
        wrapper = stats.read(path / f'worker/gpu-layout-quality-wrapper-rank{rank}.json')
        admission = stats.read(path / f'worker/gpu-layout-entry-rank{rank}.json')
        end = stats.read(path / f'worker/gpu-layout-completed-rank{rank}.json')
        require(wrapper['schema'] == 'sft31_gpu_input_layout_quality_wrapper_v1'
            and wrapper['rank'] == rank and wrapper['actual_original_SFT_argv'] == actual
            and wrapper['outer_entry_sha256'] == PINS[ENTRY] and wrapper['shared_entry_sha256'] == PINS[SHARED]
            and wrapper['plan_sha256'] == PINS[PLAN] and wrapper['shared_lifecycle_and_native_math_unchanged']
            and wrapper['quality_reference'] == plan['reference']['job'], 'Actual six-rank original-SFT argv witness')
        require(admission['rank'] == end['rank'] == rank and admission['mode'] == end['mode'] == 'gpu'
            and admission['entry_sha256'] == end['entry_sha256'] == PINS[SHARED]
            and admission['plan_sha256'] == PINS[PLAN] and admission['source_sha256'] == plan['source_sha256'],
            'Shared lifecycle remains original; outer lineage is separately witnessed')
        require(admission['selected_before_native_use'] and admission['factory_selector_alias_exact']
            and admission['norm_GPU_clear_alias_exact'] and admission['cache_at_admission']['native_forward_calls'] == 0
            and end['NCCL_destroyed'] and end['all60_layers_staged'] and end['full_clear_complete'],
            'Original aliases/all60/staging-before-use/NCCL cleanup')
        clear = end['after_full_clear']
        require(all(clear[k] == 0 for k in ('CPU_prepared_bytes', 'GPU_current_layer_bytes', 'CPU_input_layout_bytes',
            'CPU_projection_entries', 'GPU_projection_entries', 'CPU_input_layout_entries')), 'Original full clear')
        row = clear['input_layout_stage_observation']['rowmajor_cache']
        require(row['host_rowmajor_bytes'] == row['host_stem_entries'] == 0
            and row['current_layer'] is None and not row['cache_contains_CUDA_tensors'], 'Host-only row cache closure')
    # The old reader's full analyze() admission is deliberately not used. Its
    # frozen schedule helper consumes the actual original argv after the new
    # wrapper/plan/witness admission above has proved every argument.
    executed = dict(item, job=dict(job, command=actual))
    return plan, stats.derive_protocol(executed)


def paired_rows(a, b, diag):
    ra, rb = a['result'], b['result']
    for key in ('model', 'precision', 'world_size', 'lora_rank', 'lora_alpha', 'model_config_sha256',
        'checkpoint_header_sha256', 'checkpoint_bytes', 'torch', 'transformers', 'uuids', 'inputs_sha256',
        'input_helper_sha256', 'measurement_scope', 'assignment', 'attention', 'activation_storage', 'softmax',
        'native_prepared_cache', 'native_host_input_cache', 'checkpoint_cache', 'source_sha256', 'campaign_mutations'):
        require(key in ra and ra[key] == rb[key], 'Unchanged original training/scoring identity: ' + key)
    require(ra['model'] == '31b' and ra['world_size'] == 6 and ra['lora_rank'] == 32 and ra['lora_alpha'] == 64
        and ra['native_prepared_cache'] == 'gpu_only' and ra['native_host_input_cache'] == 'layer'
        and not ra['diagnostic_timing'] and not rb['diagnostic_timing'], 'Unprofiled cached-vs-layout cohort')
    for rank, (ar, br) in enumerate(zip(ra['per_rank'], rb['per_rank'])):
        require(ar['parameter_names'] == br['parameter_names'] and len(ar['parameter_names']) == 220
            and ar['initial_adapter_sha256'] == br['initial_adapter_sha256'], 'Actual frozen initial adapters')
        for index, (x, y) in enumerate(zip(ar['rows'], br['rows'])):
            require(all(x[k] == y[k] for k in ('repetition', 'warmup', 'batch_index', 'batch_sha256',
                'input_tokens', 'target_tokens', 'global_input_tokens', 'global_target_tokens', 'optimizer_step')),
                'Exact current batch/mask/continuous optimizer schedule')
            for row in (x, y):
                require(all(math.isfinite(row[k]) and row[k] >= 0 for k in diag.PHASES)
                    and diag.close(sum(row[k] for k in diag.PHASES), row['step_seconds']), 'Original phase intervals')
            diag.validate_cache(y['native_prepared_cache_observation'], 'gpu', rank)
            old = x['native_prepared_cache_observation']
            new = y['native_prepared_cache_observation']
            require(all(old[k] == new[k] for k in ('native_forward_calls', 'native_repack_calls')),
                    'Same original native request counts')
            require(old['CPU_input_layout_hits'] + old['CPU_input_layout_misses'] == old['native_repack_calls']
                and old['CPU_input_layout_cache_enabled'] and not old['CPU_prepared_mirror_enabled']
                and old['CPU_prepared_bytes'] == 0 and old['no_CPU_mirror_device_index'] == rank,
                'Reference original host-cache roles retained')
    for item in (a, b):
        result = item['result']
        for index, aggregate in enumerate(result['aggregate'], 1):
            rows = [r['rows'][index] for r in result['per_rank']]
            require(diag.close(aggregate['step_seconds'], max(r['step_seconds'] for r in rows))
                and diag.close(aggregate['loss'], math.fsum(r['global_loss_contribution'] for r in rows))
                and diag.close(aggregate['input_tokens_per_second'], aggregate['input_tokens'] / aggregate['step_seconds']),
                'Actual aggregate time/loss/rate')
            joules = [r['energy']['joules'] for r in rows]
            require((aggregate['joules'] is None) == any(v is None for v in joules), 'Missing counters remain null')
            if aggregate['joules'] is not None:
                require(all(math.isfinite(v) and v >= 0 for v in joules)
                    and diag.close(aggregate['joules'], math.fsum(joules)), 'Raw update board energy sum')
        loop = result['measured_loop']
        require(diag.close(loop['seconds'], max(r['measured_loop_energy']['seconds'] for r in result['per_rank']))
            and diag.close(loop['input_tokens_per_second'], 58910 / loop['seconds']), 'Actual six-update loop denominator')
        energies = [r['measured_loop_energy']['joules'] for r in result['per_rank']]
        require((loop['joules'] is None) == any(v is None for v in energies), 'Missing loop energy remains null')
        if loop['joules'] is not None:
            require(all(math.isfinite(v) and v >= 0 for v in energies)
                and diag.close(loop['joules'], math.fsum(energies)), 'Actual six-board loop energy sum')


def analyze(candidate):
    for path, digest in PINS.items():
        require(stats.sha(path) == digest, 'Sealed admission/statistical helper changed: ' + str(path))
    sealed = stats.read(PLAN)
    a, b = stats.load_job(Path(sealed['reference']['job'])), stats.load_job(candidate)
    report = {'schema': 'sft31_gpu_input_layout_quality_readout_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'native': str(a['path']), 'candidate': str(b['path']), 'automatic_promotion': False,
        'receipts': [item['receipt'] for item in (a, b)], 'reference_reused': True,
        'performance_comparison_scope': 'Current candidate versus retained same-boot cached reference, not a fresh matched timing pair'}
    if not all(stats.completed(item) for item in (a, b)):
        return dict(report, status='INCOMPLETE_PAIR_NO_MATCHED_QUALITY_OR_SPEED_CLAIM',
                    available_quality=[item['quality'] for item in (a, b)])
    plan, protocol = candidate_admission(b)
    require(stats.derive_protocol(a) == protocol, 'Same archived six-batch/heldout contract')
    for path, digest in plan['reference']['metadata_sha256'].items():
        require(stats.sha(Path(path)) == digest, 'Sealed reused reference metadata changed')
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(a['launch'][key] == b['launch'][key], 'Actual reference-reuse runtime changed: ' + key)
    for path, digest in a['job']['source_sha256'].items():
        if Path(path).name not in REFERENCE_PREPARATION_ONLY:
            require(b['job']['source_sha256'].get(path) == digest, 'Original runtime dependency changed: ' + path)
    diag = shared_diagnostics()
    paired_rows(a, b, diag)
    qa, qb = [item['quality'] for item in (a, b)]
    for item in (a, b):
        stats.verify_quality(item['quality'])
        require(item['quality'] == item['result']['heldout_quality'], 'Standalone and published quality agree')
        require(all(q['inputs_sha256'] == plan['quality']['fixture_sha256'] for q in item['quality'].values()),
                'Pinned common heldout fixture')
    export = [stats.verify_export(item) for item in (a, b)]
    for row in export[0]:
        path = a['path'] / f"worker/rank{row['rank']}.training-state.safetensors"
        require(row['local_tensor_sha256'] == plan['reference']['prior_verified_export_sha256'][str(path)],
                'Retained reference final-state payload changed')
    # Raw-array diagnostics are bounded and run only after clean close/admission.
    import numpy as np
    gradients, named = [], []
    for rank, (x, y) in enumerate(zip(a['result']['per_rank'], b['result']['per_rank'])):
        names = {f'parameter_{i}': name for i, name in enumerate(x['parameter_names'])}
        observed = diag.arrays(a['path'] / f'worker/rank{rank}.gradients.safetensors',
            b['path'] / f'worker/rank{rank}.gradients.safetensors', names, np, gradient=True)
        require(observed['raw_ordered_tensor_sha256'] == [r['rows'][1]['gradient_sha256'] for r in (x, y)],
                'Actual retained update1 preclip gradient payloads')
        gradients.append(dict(physical_gpu=rank, **observed))
        named.extend(dict(t, physical_gpu=rank) for t in observed['named_tensors'])
    ia, ib = [q['initial']['score']['nll'] for q in (qa, qb)]
    fa, fb = [q['update6']['score'] for q in (qa, qb)]
    bound = stats.bootstrap(fa['per_repo'], fb['per_repo'], samples=10000, seed=7)
    delta, margin = fb['nll'] - fa['nll'], .01
    point, upper = delta <= margin, bound['upper95_nats_per_token'] <= margin
    status = ('PILOT_NLL_NONINFERIORITY_SUPPORTED' if point and upper else
              'PILOT_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN' if not point else 'PILOT_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE')
    loops = [item['result']['measured_loop'] for item in (a, b)]
    def tails(key):
        return sorted([{'group': name, 'native_nll': row['nll'], 'candidate_nll': fb[key][name]['nll'],
            'delta_nats': fb[key][name]['nll'] - row['nll'], 'target_tokens': row['target_tokens']}
            for name, row in fa[key].items()], key=lambda row: row['delta_nats'], reverse=True)
    files = [Path(__file__), *PINS]
    for item in (a, b):
        files += [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
        files += list((item['path'] / 'worker').glob('*.json')) + list((item['path'] / 'worker').glob('*.safetensors'))
    full_hashes = [stats.sha(item['path'] / 'worker/adapters.full.safetensors') for item in (a, b)]
    require(full_hashes[0] == plan['reference']['prior_verified_export_sha256'][str(a['path'] / 'worker/adapters.full.safetensors')],
            'Retained full adapter payload changed')
    return dict(report, status=status, derived_protocol=protocol, quality_margin_nats_per_token=margin,
        initial_native_nll=ia, initial_candidate_nll=ib, initial_score_difference_diagnostic=ib-ia,
        final_native_nll=fa['nll'], final_candidate_nll=fb['nll'], final_delta_nats_per_token=delta,
        point_within_margin=point, one_sided_upper95_within_margin=upper, repo_bootstrap=bound,
        per_repo=tails('per_repo'), per_task=tails('per_task'), per_family=tails('per_family'),
        first_observed_equivalent_quality=stats.observed_target(ia, fa['nll'], fb['nll'], margin, *loops, candidate_initial=ib),
        performance={'native': loops[0], 'candidate': loops[1],
            'throughput_change_pct': diag.change(loops[0]['input_tokens_per_second'], loops[1]['input_tokens_per_second']),
            'training_time_change_pct': diag.change(loops[0]['seconds'], loops[1]['seconds']),
            'training_energy_change_pct': diag.change(loops[0]['joules'], loops[1]['joules'])},
        implementation_diagnostics={'training_loss_max_absolute_difference': max(abs(x['loss']-y['loss'])
            for x,y in zip(a['result']['aggregate'], b['result']['aggregate'])),
            'all_update_gradient_hashes_equal': all([r['gradient_sha256'] for r in x['rows'][1:]]
                == [r['gradient_sha256'] for r in y['rows'][1:]] for x,y in zip(a['result']['per_rank'],b['result']['per_rank'])),
            'full_adapter_file_SHA256': full_hashes, 'update1_raw_gradient_per_GPU': gradients,
            'largest_named_update1_gradient_relative_l2': sorted(named, key=lambda t:
                t['relative_l2'] if t['relative_l2'] is not None else math.inf, reverse=True)[:20],
            'scope': 'Retained raw preclip gradients are update1 from common initial state; later rows retain finite norms/nonzeroA counts and hashes, without raw arrays. Final adapter/Adam exports are after update6. Gradient/weight differences are diagnostics separate from heldout quality.'},
        export_state_metadata=export, all60_layers_staged_and_caches_released=True,
        phase_rank_max_seconds={k: [[max(r['rows'][i][k] for r in item['result']['per_rank'])
            for i in range(1,7)] for item in (a,b)] for k in diag.PHASES},
        stages=[stats.stage_energy(item['result'], item['quality']) for item in (a,b)],
        pipeline_wall_seconds=[item['receipt']['wall_seconds'] for item in (a,b)],
        candidate_cache_ledgers=[{'physical_gpu': rank, 'rows': [row['native_prepared_cache_observation']
            for row in item['rows']]} for rank,item in enumerate(b['result']['per_rank'])],
        whole6_training_DRAM_GB_s=None, whole6_training_PCIe_wire_GB_s=None,
        evidence_sha256={str(path): stats.sha(path) for path in files},
        limits=['One training seed, six updates, one heldout fixture; no convergence, repair quality or multi-seed claim.',
            'Paired repository bootstrap represents heldout sampling uncertainty, not training replication.',
            'Historical cached quality reference is reused; performance ratios are not a fresh matched pair.',
            'Phase maxima are descriptive and must not be summed as a critical path.',
            'Logical staging/cache bytes are not DRAM or PCIe wire counters; whole-six bandwidth remains unmeasured.',
            'Observed board-energy stages omit export/bookkeeping gaps; complete pipeline energy remains null.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {32, 33})
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.05):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    report = analyze(args.candidate.resolve())
    stop.set(); watcher.join(timeout=1)
    report['reader_revision'] = 3
    report['reader_sha256'] = stats.sha(Path(__file__))
    report['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'max_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RSS_cap_bytes': 1024**3, 'timeout_seconds': 110, 'Torch_imports': 0, 'GPU_contexts': 0}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({key:report.get(key) for key in ('status','final_candidate_nll','final_delta_nats_per_token','performance')}))
