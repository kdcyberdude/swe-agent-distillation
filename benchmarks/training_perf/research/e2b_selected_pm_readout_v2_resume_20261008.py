"""Default-off independent selected-path PM source/trajectory/counter readout."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent)]
import sft_pm_pcie_readout_v1 as strict
from e2b_norm_capture_readout_resume_20261008 import IDENTITY, ROW_KEYS
from e2b_pointer_profile_readout_v2_resume_20261008 import argument, read, require, sha
from pm_sft_pcie_rank_v1 import boundary_lines, phase_lines

pm, five = strict.pm, strict.five
ROOT_FIELDS = {'root_independent_source_review', 'root_independent_source_review_sha256'}


def bounded_jsonl(path):
    require(Path(path).stat().st_size <= 128 * 2**20, 'PM JSONL exceeds128MiB CPU bound')
    rows = []
    with Path(path).open() as stream:
        for line in stream:
            require(len(line) <= 2**20 and len(rows) < 150000, 'PM JSONL record/count bound exceeded')
            if line.strip():
                rows.append(json.loads(line))
    return rows


def protected_plan(plan, preparation, expected):
    require(plan['schema'] == 'e2b_selected_PM_plan_v1' and plan['dispatch_admitted'] is True
            and plan['default_off'] is False, 'Actual PM root dispatch/default-off contract differs')
    for key, value in preparation.items():
        if key not in {'dispatch_admitted', 'default_off', 'source_sha256'}:
            require(plan[key] == value, 'Protected PM preparation differs: ' + key)
    require(set(plan) - set(preparation) == ROOT_FIELDS
            and plan['root_independent_source_review'] == expected['root_review']['path']
            and plan['root_independent_source_review_sha256'] == expected['root_review']['sha256'],
            'Exactly the two reviewed root metadata fields are required')
    require(all(plan['source_sha256'].get(path) == digest for path, digest in preparation['source_sha256'].items()),
            'Local source superset replaced a preparation pin')
    require(plan['sft_arguments'] == [*plan['trainer_arguments'], '--output', '{output}']
            and argument(plan['trainer_arguments'], 'repeats') == '1'
            and not set(plan['trainer_arguments']).intersection({'--profile', '--profile-shapes', '--quality-inputs', '--export-adapters', '--output'}),
            'Original selected wrapper argv field or PM/no-Kineto contract differs')


def exact_rows(result, reference):
    require(all(result[key] == reference[key] for key in IDENTITY) and result['world_size'] == 6
            and result['campaign_mutations'] == 0 and result['diagnostic_timing'] is True
            and not result['full_adapter_export'] and 'heldout_quality' not in result,
            'Selected PM source/model/objective/diagnostic identity differs')
    require([row['rank'] for row in result['per_rank']] == list(range(6)), 'All six result ranks required')
    for rank, actual in enumerate(result['per_rank']):
        control = reference['per_rank'][rank]
        require(actual['initial_adapter_sha256'] == control['initial_adapter_sha256']
                and actual['parameter_names'] == control['parameter_names'] and len(actual['parameter_names']) == 100
                and len(actual['rows']) == 2 and len(control['rows']) == 7, 'Initial state/100 adapters/two-pass schedule differs')
        for index, (row, old) in enumerate(zip(actual['rows'], control['rows'][:2])):
            require(all(row[key] == old[key] for key in ROW_KEYS) and row['repetition'] == index
                    and row['profiled'] is False and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0,
                    'All12 original warmup/update1 loss/gradient/input/Adam witnesses differ')
    return {'all6_ranks': True, 'all12_first_two_rows_exact': True, 'all100_adapter_gradient_hashes_per_row_exact': True,
            'initial_adapter_digests_exact': True, 'final_step1_vs_step6_state_comparison': False}


def runtime_witnesses(path, plan, digest, launch, result, anchors, phases, layers, first_line):
    original = [*plan['trainer_arguments'], '--output', str(path / 'worker')]
    collection, trainer = sorted(launch['cores'])[24:], sorted(launch['cores'])[:24]
    witnesses = []
    for rank in range(6):
        adapter, norm, compact, pointer, composition = [read(path / f'worker/{name}-rank{rank}.json') for name in
            ('selected-PM-runtime', 'fused-norm-runtime', 'compact-runtime', 'pointer-product-runtime', 'compact-pointer-runtime')]
        require(adapter['schema'] == 'e2b_selected_PM_rank_runtime_v1' and adapter['rank'] == rank
                and adapter['completed'] is True and adapter['plan_sha256'] == digest
                and adapter['entry_sha256'] == plan['source_sha256'][plan['rank_adapter']]
                and adapter['original_SFT_source_sha256'] == plan['source_sha256'][plan['sft_worker']]
                and adapter['original_SFT_source_forks'] == 0 and adapter['selected_norm_arm'] == 'fused'
                and adapter['selected_compact_pointer'] is True and adapter['energy_boundary_delegations'] == 1
                and adapter['BoardEnergy_snapshot_restored'] is True and adapter['norm_loader_restored'] is True
                and adapter['all_nested_loaders_restored'] is True and adapter['patched_nested_loader_count'] == 2
                and adapter['original_SFT_arguments'] == original and adapter['CPU_affinity'] == trainer
                and adapter['tensor_clones'] == adapter['tensor_captures'] == 0
                and all(adapter[key] is False for key in ('Kineto_enabled', 'performance_evidence', 'quality_evidence', 'automatic_promotion')),
                'Selected PM original-main/loader/restoration/CPU witness differs')
        boundary = adapter['boundary']
        require(boundary['completed'] is True and boundary['active'] is False and boundary['calls'] == 6
                and boundary['boundary_lines'] == anchors and boundary['phase_lines'] == {str(k): v for k, v in phases.items()}
                and boundary['original_main_filename'] == plan['sft_worker'] and boundary['original_main_first_line'] == first_line,
                'Actual original energy callback schedule/code differs')
        require(norm['schema'] == 'e2b_fused_norm_SFT_runtime_v1' and norm['rank'] == rank and norm['completed'] is True
                and norm['plan_sha256'] == digest and norm['entry_sha256'] == plan['source_sha256'][plan['norm_entry']]
                and norm['kernel_sha256'] == plan['source_sha256'][plan['norm_kernel']]
                and norm['norm_arm'] == 'fused' and norm['candidate_active'] is True
                and norm['original_norm_method_restored'] is True and norm['original_composition_delegations'] == 1
                and norm['original_SFT_source_forks'] == 0 and norm['heldout_no_grad_uses_original_norm'] is True
                and norm['unscaled512_uses_original_norm'] is True and norm['automatic_promotion'] is False,
                'Selected Norm source/dispatch/restoration differs')
        types = ('1536_scale1', '256_scale1', '512_scale1', '256_scale0')
        calls = norm['calls']
        require(all(type(value) is int and value >= 0 for value in calls.values())
                and set(calls) <= {'native_no_grad', 'native_unsupported'} | {p + '_' + t for p in ('forward', 'backward') for t in types}
                and all(calls.get(p + '_' + t, 0) > 0 for p in ('forward', 'backward') for t in types)
                and calls.get('native_no_grad', 0) == 0 and calls.get('native_unsupported', 0) > 0,
                'Four supported norm operations/native fallback/no-quality route missing')
        active = rank in (2, 3, 4)
        for witness, arm in ((pointer, 'pointer'), (compact, 'compact')):
            require(witness['rank'] == rank and witness['arm'] == arm and witness['completed'] is True
                    and witness['plan_sha256'] == digest and witness['actual_original_SFT_argv'] == original,
                    'Selected attention actual argv/source witness differs')
        require((pointer['QK_calls'], pointer['dP_calls'], compact['backward_calls'])
                == ((layers * 4, layers * 2, layers * 2) if active else (0, 0, 0)), 'Two-pass attention execution count differs')
        tokens = result['per_rank'][rank]['rows'][1]['input_tokens']
        wanted = {(op, tokens, (256, 2048, 1)) for op in ('QK', 'dP')} if active else set()
        require({(v['operation'], v['tokens'], tuple(v['operand_stride'])) for v in pointer['live_layouts']} == wanted,
                'Pointer live geometry differs')
        require(all(len(v['query_stride']) == len(v['incoming_stride']) == 4 for v in compact['live_layouts'])
                and {(v['tokens'], tuple(v['query_stride'][1:]), tuple(v['incoming_stride'][1:])) for v in compact['live_layouts']}
                == ({(tokens, (256, 2048, 1), (2048, 256, 1))} if active else set()), 'Compact live Q/incoming geometry differs')
        require(composition['schema'] == 'e2b_compact_pointer_composition_runtime_v1' and composition['rank'] == rank
                and composition['arm'] == 'compact' and composition['completed'] is True and composition['plan_sha256'] == digest
                and composition['entry_source_sha256'] == plan['source_sha256'][plan['composition_entry']]
                and composition['original_SFT_delegations'] == 1 and composition['original_SFT_source_forks'] == 0
                and composition['compact_backward_enabled'] is True and composition['pointer_products_enabled_in_both_arms'] is True
                and composition['automatic_promotion'] is False, 'Selected composition routing differs')
        witnesses.append({'rank': rank, 'adapter': adapter, 'norm': norm, 'pointer': pointer, 'compact': compact, 'composition': composition})
    return witnesses, trainer, collection


def admission(path, prespec):
    expected = prespec['expected']
    job, launch, queue = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(path.name == job['label'] == queue['label'] == expected['label']
            and sha(path / 'job.json') == launch['job_sha256'] == expected['manifest_sha256'], 'Wrong exact PM job/manifest')
    require(queue['reason'] == 'completed' and queue['exit_code'] == 0 and queue['timed_out'] is False
            and not queue.get('resource_violation') and 0 < queue['wall_seconds'] <= 180, 'Original180s PM queue cost/receipt failed')
    actual = [v.replace('{output}', str(path / 'worker')) for v in job['command']]
    require(job['command'] == expected['command'] and launch['command'] == queue['command'] == actual
            and job['source_sha256'] == launch['source_sha256'] and job['decision'] == launch['decision'] == queue['decision'],
            'Actual PM launch argv/source/decision differs')
    plan_path = argument(job['command'], 'plan')
    digest = job['source_sha256'][plan_path]
    require(plan_path == expected['plan']['path'] and digest == expected['plan']['sha256'], 'Unreviewed archived PM plan')
    for name, value in job['source_sha256'].items():
        require(Path(name).is_relative_to(ROOT) and sha(path / 'sources' / value) == value, 'Local archived source changed: ' + name)
    plan = read(path / 'sources' / digest)
    require(sha(prespec['preparation']['path']) == prespec['preparation']['sha256'], 'Frozen PM preparation changed')
    preparation = read(prespec['preparation']['path'])
    protected_plan(plan, preparation, expected)
    require(job['source_sha256'] == {**plan['source_sha256'], plan_path: digest}, 'Exact local source closure differs')
    for key in ('kind', 'gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib', 'timeout_seconds', 'max_gpu_memory_mib'):
        require(job[key] == plan['resources'][key], 'Original PM resource scope differs: ' + key)
    require(job['kind'] == 'diagnostic' and job['diagnostic_timing'] is True and job['environment'] == {}
            and job['gpus'] == launch['gpus'] == queue['gpus'] == list(range(6))
            and len(launch['cores']) == len(set(launch['cores'])) == 26 and launch['uuids'] == plan['uuids'], 'Exclusive six-card/26CPU diagnostic differs')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == plan['uuids']
            and launch['environment']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
            and all(launch['environment'][key] == '4' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Ordered UUID/math-thread environment differs')
    capture, sync = path / 'worker/pm', path / 'worker/pm_sync'
    receipt, config, result = read(capture / 'receipt.json'), read(sync / 'config.json'), read(path / 'worker/result.json')
    require(receipt['status'] == 'selected_rank_diagnostic_completed' and receipt['enabled'] is True
            and receipt['collector_exit_code'] == receipt['trainer_exit_code'] == 0
            and receipt['selected_physical_gpu'] == receipt['selected_rank'] == 2
            and receipt['selected_uuid'] == plan['uuids'][2] and receipt['repetition'] == 1
            and receipt['selected_plan_sha256'] == digest and receipt['selected_controller_source_fork_sha256'] == plan['controller_source_fork_sha256']
            and receipt['original_SFT_source_forks'] == 0 and receipt['Kineto_enabled'] is False,
            'PM controller selected pipeline/completion identity differs')
    require(receipt['sampling_seconds_max'] == 15 and receipt['trainer_timeout_seconds'] == 150
            and receipt['collection_timeout_seconds'] == 120 and receipt['profiler_extra_gpu_bytes_max'] == 32 * 2**20
            and receipt['native_training_rss_bytes_max'] == 207 * 2**30
            and receipt['collection_rss_bytes_max'] == 2**30 and receipt['collection_cpu_seconds_max'] == 120,
            'Declared immutable controller/collector caps differ')
    require(config['selected_plan'] == plan_path and config['selected_plan_sha256'] == digest
            and config['rank_adapter_sha256'] == plan['source_sha256'][plan['rank_adapter']]
            and config['worker_sha256'] == plan['source_sha256'][plan['sft_worker']]
            and config['repetition'] == 1 and config['output'] == str(path / 'worker') and config['uuids'] == plan['uuids'],
            'Controller/rank rendezvous config differs')
    for name, value in receipt['output_sha256'].items():
        require(Path(name).is_relative_to(path) and sha(name) == value, 'Retained PM output changed: ' + name)
    for name, value in receipt['source_sha256'].items():
        require(plan['source_sha256'].get(name) == value and sha(capture / 'code' / Path(name).name) == value,
                'PM controller source snapshot differs')
    attachment_pin = plan['PM']['collector_attachment']
    attachment = read(path / 'sources' / attachment_pin['sha256'])
    require(job['source_sha256'][attachment_pin['path']] == attachment_pin['sha256']
            and receipt['collector_manifest_sha256'] == attachment_pin['sha256']
            and receipt['collector_runtime_sha256'] == attachment['runtime_required_sha256'], 'Collector attachment/runtime closure differs')
    external = {name: value for name, value in attachment['runtime_required_sha256'].items() if not Path(name).is_relative_to(ROOT)}
    require(external == plan['external_runtime_sha256'] and len(external) == 4, 'Four declared external runtime pins differ')
    for name, value in attachment['runtime_required_sha256'].items():
        require((plan['source_sha256'].get(name) if Path(name).is_relative_to(ROOT) else external.get(name)) == value
                and sha(name) == value, 'Runtime library/collector source changed: ' + name)
    base = (path / 'sources' / plan['controller_fork']['original_sha256']).read_text()
    fork = base
    for patch in plan['controller_fork']['unique_source_substitutions']:
        require(fork.count(patch['old']) == 1, 'Unique controller fork source seam differs')
        fork = fork.replace(patch['old'], patch['new'], 1)
    require(hashlib.sha256(fork.encode()).hexdigest() == plan['controller_source_fork_sha256'], 'Actual controller source fork differs')
    sft = (path / 'sources' / config['worker_sha256']).read_text()
    anchors, phases = boundary_lines(sft), phase_lines(sft)
    reference_path = Path(prespec['reference']['job'])
    require(str(reference_path) == plan['repeatability']['reference_job']
            and sha(reference_path / 'worker/result.json') == prespec['reference']['result_sha256'], 'SelectedNorm6 reference binding changed')
    reference_receipt = read(reference_path / 'receipt.json')
    require(reference_receipt['reason'] == 'completed' and reference_receipt['exit_code'] == 0 and reference_receipt['timed_out'] is False,
            'Selected trajectory reference did not complete')
    repeated = exact_rows(result, read(reference_path / 'worker/result.json'))
    for rank in range(6):
        require(read(path / f'worker/rank{rank}.json') == {'rank': rank, 'rows': result['per_rank'][rank]['rows']}, 'Raw rank/result record differs')
    model = read(path / 'sources' / plan['source_sha256'][str(ROOT / 'models/gemma-4-E2B-it/config.json')])
    layers = model['text_config']['layer_types'].count('sliding_attention')
    first_line = next(n.lineno for n in ast.parse(sft).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    witnesses, trainer, collection = runtime_witnesses(path, plan, digest, launch, result, anchors, phases, layers, first_line)
    require(receipt['trainer_cpu_cores'] == trainer and receipt['collection_cpu_cores'] == collection
            and receipt['peak_collection_rss_bytes'] <= 2**30 and receipt['peak_collection_cpu_seconds'] <= 120
            and receipt['peak_summed_native_training_rss_bytes'] <= 207 * 2**30, 'Observed collector/native resource scope exceeded')
    trainer_command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
        '--nproc-per-node=6', '--', plan['rank_adapter'], '--run', '--worker-sha256', config['worker_sha256'], '--',
        *plan['trainer_arguments'], '--output', str(path / 'worker')]
    require(receipt['trainer_command'] == trainer_command, 'Actual trainer/default-off/separator argv differs')
    lab = ROOT / 'grpo_workstation_lab/orchestration'
    lease_paths = {str(lab / 'lease.lock')} | {str(lab / 'gpu-leases' / (uuid + '.lock')) for uuid in plan['uuids']}
    require(set(receipt['inherited_lease_paths_fds']) == lease_paths
            and all(type(v) is int and v >= 3 for v in receipt['inherited_lease_paths_fds'].values()), 'Inherited original held lease descriptors differ')
    rendezvous = {}
    for kind, key in (('ready', 'native_training_ready'), ('start', 'rank_starts'), ('stop', 'rank_stops')):
        rows = [read(sync / f'rank{rank}.{kind}.json') for rank in range(6)]
        require(rows == receipt[key] and all(row['rank'] == rank and row['token'] == config['token'] for rank, row in enumerate(rows)),
                'Raw/receipt rank rendezvous differs')
        rendezvous[kind] = rows
    ready = rendezvous['ready']
    require(len({row['pid'] for row in ready}) == 6 and receipt['native_training_pids'] == sorted(row['pid'] for row in ready)
            and all(row['uuid'] == plan['uuids'][rank] and row['world'] == 6 and row['repetition'] == 1
                and row['worker_sha256'] == config['worker_sha256'] and row['selected_plan_sha256'] == digest
                and row['boundary_lines'] == anchors for rank, row in enumerate(ready)), 'All6 ready PID/source/UUID identity differs')
    graphics, native_pids = set(receipt['baseline_graphics_pids']), set(receipt['native_training_pids'])
    for key, allowed in (('owners_before_training', set()), ('paused_native_training_baseline', native_pids)):
        snapshot = receipt[key]
        require(not snapshot['active_lab_jobs'] and snapshot['gpus']['2']['uuid'] == plan['uuids'][2], 'Captured owner/lease admission changed')
        require(all((row['pid'] in graphics and row['type'] == 'G') or (row['pid'] in allowed and row['type'] in ('C', 'C+G', 'G'))
                    for row in snapshot['gpus']['2']['owners']), 'Unexpected raw selected GPU owner')
    return {'job': job, 'launch': launch, 'queue': queue, 'plan': plan, 'receipt': receipt, 'config': config, 'result': result,
            'capture': capture, 'sync': sync, 'repeated': repeated, 'witnesses': witnesses, 'rendezvous': rendezvous}


def counters(item, prespec):
    capture, receipt, config = item['capture'], item['receipt'], item['config']
    records = bounded_jsonl(capture / 'capture.jsonl')
    samples = five.validate_raw_five(records)
    _, summary, counter_config = strict.capture_integrity(five.projected_dram(records))
    require(summary == receipt['counter_summary'] and counter_config['chip'] == 'ad102', 'Raw/controller strict DRAM summary differs')
    require(sha(capture / 'counter-image-before-final.bin') == sha(capture / 'counter-image.bin'), 'Stopped counter image changed')
    metrics = [row for row in records if row['type'] == 'metric']
    require([row['name'] for row in metrics] == five.METRICS
            and all(row['unit'] == 'byte' and row['scope'] == 'device' for row in metrics), 'Actual five metric order/unit/scope differs')
    targets, ready_rows = [[row for row in records if row['type'] == name] for name in ('target', 'ready')]
    require(len(targets) == len(ready_rows) == 1, 'Unique counter target/ready required')
    target, ready = targets[0], ready_rows[0]
    require(target['uuid'] == item['plan']['uuids'][2] and target['physical_index'] == 2 and target['cuda_ordinal'] == 0
            and target['trigger'] == 'GPU_TIME_INTERVAL' and target['period_ns'] == 1000000 and target['append'] == 'KEEP_OLDEST',
            'Actual counter target/protocol differs')
    start, stop = item['rendezvous']['start'][2], item['rendezvous']['stop'][2]
    require(ready == receipt['collector_ready'] and ready['first_sample_discard'] and ready['guard_completed_samples'] > 0
            and ready['monotonic_ns'] <= start['monotonic_before_ns']
            and ready['device_used_after_guard'] - target['setup_device_used_before'] <= 32 * 2**20, 'Guard/paused32MiB memory setup failed')
    resources = [row for row in records if row['type'] == 'resources']
    require(resources and all(row['cpu_affinity'] == receipt['collection_cpu_cores'] and row['process_thread_count'] <= 32
            and all(set(t['affinity']).issubset(row['cpu_affinity']) for t in row['threads']) for row in resources),
            'Actual collector SDK thread/CPU evidence differs')
    alignment, window = strict.clock_alignment(records), strict.rank_window(start, stop)
    covered = strict.contained_five(samples, window, alignment)
    phases = []
    for rank in range(6):
        events = bounded_jsonl(item['sync'] / f'rank{rank}.phases.jsonl')
        windows = strict.phase_windows(events, config['token'], rank, 1)
        measured = item['result']['per_rank'][rank]['rows'][1]
        a, b = item['rendezvous']['start'][rank], item['rendezvous']['stop'][rank]
        require(measured['energy']['seconds'] == b['energy_monotonic_seconds'] - a['energy_monotonic_seconds'],
                'Original update energy timestamp duration differs')
        for index, phase in enumerate(('forward', 'backward')):
            require(len(measured['phase_energy'][phase]) == 1 and measured['phase_energy'][phase][0]['seconds']
                    == events[index * 2 + 1]['energy_monotonic_seconds'] - events[index * 2]['energy_monotonic_seconds'],
                    'Original per-example phase energy timestamp duration differs')
        if rank == 2:
            phases = [{**row, 'counters': strict.contained_five(samples, row['window'], alignment)} for row in windows]
    rates = bounded_jsonl(capture / 'nvml-pcie.jsonl')
    require(rates and all(row['uuid'] == target['uuid'] and math.isfinite(row['rx_KB_s']) and math.isfinite(row['tx_KB_s'])
            and row['rx_KB_s'] >= 0 and row['tx_KB_s'] >= 0 and row['monotonic_before_ns'] <= row['monotonic_after_ns']
            for row in rates), 'Independent NVML rate ledger missing/nonfinite')
    inside = [row for row in rates if row['monotonic_before_ns'] >= window['certain_start_ns'] and row['monotonic_after_ns'] <= window['certain_end_ns']]
    return {'covered_update': covered, 'rank_boundary_window': window, 'clock_alignment': alignment, 'phases': phases,
        'measurement_metrics': metrics, 'capture_integrity': {'one_pass': 1, 'whole_guard0_discarded': True,
            'all_five_columns_online_final_exact': True, 'stopped_image_unchanged': True, 'raw_samples': len(samples),
            'overflow': False, 'incomplete_trailing_samples': 0},
        'NVML_observations': {'samples': len(rates), 'query_brackets_contained_in_update': len(inside),
            'median_RX_KB_s': statistics.median(row['rx_KB_s'] for row in inside) if inside else None,
            'median_TX_KB_s': statistics.median(row['tx_KB_s'] for row in inside) if inside else None,
            'negotiated_generation_width': sorted({(r['negotiated_generation'], r['negotiated_width']) for r in rates}),
            'integrated_bytes': None}, 'raw_record_count': len(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'Torch_imports': 0, 'counter_reads': 0}))
        return
    require(args.plan and args.job and args.output, 'Declare admitted CPU plan, exact job and fresh output')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('PM CPU120s cap')))
    signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    prespec = read(args.plan)
    require(prespec['dispatch_admitted'] is True and prespec['schema'] == 'e2b_selected_PM_CPU_readout_plan_v1', 'CPU readout requires root admission')
    for name, value in prespec['source_sha256'].items():
        require(sha(name) == value, 'CPU reader/helper source changed: ' + name)
    path = args.job.resolve()
    require(str(path) == prespec['job'], 'Exact prospectively selected PM job required')
    item = admission(path, prespec)
    measured = counters(item, prespec)
    references = {}
    for name, pin in prespec['references'].items():
        require(sha(pin['path']) == pin['sha256'], 'Retained counter reference changed')
        references[name] = read(pin['path'])
    refs, copy = references['hardware'], references['copy']
    require(copy['physical_index'] == 2 and copy['uuid'] == item['plan']['uuids'][2] and copy['mode'] == 'copy', 'Measured copy reference device differs')
    model = refs['installed']['training_gpu_models'][2]
    report = {'schema': 'e2b_selected_PM_counter_readout_v1', 'status': 'SELECTED_SOURCE_AND_STRICT_CONTAINED_COUNTERS_ADMITTED',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'job': str(path), 'physical_GPU': 2, 'UUID': item['plan']['uuids'][2],
        'selected_path': 'fusedNorm+compact/pointer; no embedding or pairedMul installation', 'diagnostic_timing': True,
        'trajectory': item['repeated'], 'runtime_witnesses': item['witnesses'], **measured,
        'reference_comparison': {'official_DRAM_GB_s': refs['gpus'][model]['vram_gb_s'], 'tested_copy_DRAM_GB_s': copy['roi']['total_gb_s'],
            'PCIe_gen4x16_encoding_ceiling_GB_s_per_direction': refs['links']['pcie4_x16']['encoding_ceiling_gb_s_per_direction'],
            'calibration': prespec['references']['PCIe_calibration'], 'no_payload_or_wire_factor_correction': True},
        'cost': {'external_seconds': item['queue']['wall_seconds'], 'external_cap_seconds': 180, 'worker_alarm_cap_seconds': 170,
            'actual_worker_elapsed_seconds': None, 'trainer_deadline_seconds': 150, 'sample_seconds_max': 15,
            'CPU_readout_seconds': time.monotonic() - began, 'CPU_peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024},
        'evidence': {'reader_sha256': sha(__file__), 'CPU_plan_sha256': sha(args.plan), 'GPU_plan_sha256': prespec['expected']['plan']['sha256'],
            'job_sha256': sha(path / 'job.json'), 'queue_receipt_sha256': sha(path / 'receipt.json'), 'PM_receipt_sha256': sha(item['capture'] / 'receipt.json')},
        'whole_update_DRAM_GB_s': None, 'six_GPU_DRAM_GB_s': None, 'whole_training_PCIe_GB_s': None, 'six_GPU_PCIe_GB_s': None,
        'PCIe_wire_bytes': None, 'PCIe_link_utilization_pct': None, 'automatic_promotion': False, 'performance_qualified': False,
        'training_quality_qualified': False, 'hardware_limit_proven': False,
        'failure_lineage': prespec['failure_lineage'],
        'limits': ['Only complete certainly-contained intervals under all clock brackets; uncovered edges/gaps and whole-update bytes remain unknown.',
            'Device-wide bytes include native/GUI/collection activity; no idle subtraction, NCCL/copy/kernel/cable-specific traffic attribution or six-GPU inference.',
            'PCIe512B-granularity counters and driver20ms rate queries are different measurements; no wire-byte, payload equality or rate integration claim.',
            'Original phase snapshot windows bind measured forward/backward; remaining gradient/optimizer/final-rank waits have no separate exact PM boundary.',
            'One target/one diagnostic update and copied bandwidth reference cannot establish a universal hardware limit; source/trajectory admission does not promote arithmetic or quality.',
            'Queue/polling resource evidence is conservative, not continuous hard memory measurement.170s worker alarm is source-bound; external receipt supplies measured elapsed time.']}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False);stream.write('\n')
    signal.alarm(0)
    print(json.dumps({'status': report['status'], 'covered_update': measured['covered_update'], 'automatic_promotion': False}))


if __name__ == '__main__':
    main()
