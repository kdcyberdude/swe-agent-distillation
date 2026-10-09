"""Strict offline current AV all-six counter/trajectory admission; default off."""
import argparse
from datetime import datetime, timezone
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
from e2b_pointer_profile_readout_v2_resume_20261008 import read, require, sha
from e2b_norm_capture_readout_resume_20261008 import IDENTITY, ROW_KEYS
from e2b_sft_critical_path_av_cache_resume_20261008 import plan_contract
from e2b_selected_pm_readout_resume_20261008 import bounded_jsonl
import sft_pm_pcie_readout_v1 as strict
from pm_sft_pcie_rank_v1 import boundary_lines, phase_lines
from e2b_sft_AV_current_bandwidth_resume_20261008_controller import PREP, ADMITTED, command

CPU_PREP = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-preparation-v1.json'
CPU_ADMITTED = HERE / 'e2b_sft_AV_current_bandwidth_resume_20261008-readout-admitted-plan-v2.json'


def rows(result, reference):
    require(all(result[key] == reference[key] for key in IDENTITY)
            and result['campaign_mutations'] == 0 and result['world_size'] == 6
            and result['diagnostic_timing'] is True and result['full_adapter_export'] is False,
            'Actual current AV model/arithmetic/input identity differs')
    require([value['rank'] for value in result['per_rank']] == list(range(6)), 'All-six original ranks required')
    for rank, actual in enumerate(result['per_rank']):
        control = reference['per_rank'][rank]
        require(actual['initial_adapter_sha256'] == control['initial_adapter_sha256']
                and actual['parameter_names'] == control['parameter_names'] and len(actual['parameter_names']) == 100
                and len(actual['rows']) == 2 and len(control['rows']) == 49, 'Initial adapter/100 parameters/two-pass schedule differs')
        for index, (actual_row, retained) in enumerate(zip(actual['rows'], control['rows'])):
            require(all(actual_row[key] == retained[key] for key in ROW_KEYS)
                    and actual_row['repetition'] == index and actual_row['profiled'] is False
                    and math.isfinite(actual_row['adapter_grad_norm']) and actual_row['adapter_grad_norm'] > 0,
                    'Actual all12 current AV warmup/update1 input/loss/100-gradient/Adam trajectory differs')
    return dict(all6_ranks=True, all12_first_two_rows_exact=True,
        all100_adapter_gradient_hashes_per_row_exact=True, initial_adapter_digests_exact=True,
        final_step1_vs_step48_state_comparison=False, quality_qualification=False)


def capture(directory, rank, plan, controller, config):
    records = bounded_jsonl(directory / 'capture.jsonl')
    samples = strict.five.validate_raw_five(records)
    _, summary, collected = strict.capture_integrity(strict.five.projected_dram(records))
    receipt = controller['collectors'][str(rank)]
    require(summary == receipt['summary'] and collected['chip'] == ('ad102' if rank in (2, 3, 4) else 'gb202'),
            'Actual single-pass architecture/raw/controller summary differs')
    require(sha(directory / 'counter-image-before-final.bin') == sha(directory / 'counter-image.bin'),
            'Immutable stopped counter image changed')
    metrics = [row for row in records if row['type'] == 'metric']
    names = (['dram__bytes_read.sum', 'dram__bytes_write.sum'] if rank in (2, 3, 4)
             else ['dram__bytes_op_read.sum', 'dram__bytes_op_write.sum']) + ['dram__bytes.sum', 'pcie__read_bytes.sum', 'pcie__write_bytes.sum']
    require([row['name'] for row in metrics] == names and all(row['unit'] == 'byte' and row['scope'] == 'device' for row in metrics),
            'Architecture-specific five-metric order/unit/scope differs')
    target_rows, ready_rows = [[row for row in records if row['type'] == name] for name in ('target', 'ready')]
    require(len(target_rows) == len(ready_rows) == 1, 'Unique target and READY required')
    target, ready = target_rows[0], ready_rows[0]
    require(target == receipt['target'] and ready == receipt['ready'] and target['uuid'] == plan['uuids'][rank]
            and target['physical_index'] == rank and target['cuda_ordinal'] == 0
            and target['trigger'] == 'GPU_TIME_INTERVAL' and target['period_ns'] == 1000000 and target['append'] == 'KEEP_OLDEST',
            'Actual collector UUID/sampling protocol differs')
    start, stop = controller['rank_starts'][rank], controller['rank_stops'][rank]
    require(ready['first_sample_discard'] and ready['guard_completed_samples'] > 0
            and ready['monotonic_ns'] <= min(row['monotonic_before_ns'] for row in controller['rank_starts'])
            and ready['device_used_after_guard'] - target['setup_device_used_before'] <= 32 * 2**20,
            'Actual all-six READY before release/paused profiler32MiB bound differs')
    resources = [row for row in records if row['type'] == 'resources']
    require(resources and all(row['cpu_affinity'] == controller['collection_cpu_cores']
            and row['peak_rss_bytes'] <= 2**30 and row['process_cpu_seconds'] <= 120
            and row['process_thread_count'] <= 32 and all(set(thread['affinity']).issubset(row['cpu_affinity']) for thread in row['threads'])
            for row in resources), 'Actual bounded collector CPU/RSS/SDK thread evidence differs')
    alignment = strict.clock_alignment(records)
    window = strict.rank_window(start, stop)
    covered = strict.contained_five(samples, window, alignment)
    # The shared reader reports AD102 column labels. Values/order are unchanged;
    # expose actual architecture-specific column names independently here.
    counts = [covered['metric_counts_bytes'][name] for name in strict.five.METRICS]
    covered['metric_counts_bytes'] = dict(zip(names, counts))
    phases = strict.phase_windows(bounded_jsonl(directory.parents[1] / f'pm_sync/rank{rank}.phases.jsonl'), config['token'], rank, 1)
    phase_counters = []
    for phase in phases:
        counters = strict.contained_five(samples, phase['window'], alignment)
        counters['metric_counts_bytes'] = dict(zip(names, [counters['metric_counts_bytes'][name] for name in strict.five.METRICS]))
        phase_counters.append({**phase, 'counters': counters})
    rates = bounded_jsonl(directory / 'nvml-pcie.jsonl')
    require(rates and all(row['uuid'] == target['uuid'] and math.isfinite(row['rx_KB_s']) and math.isfinite(row['tx_KB_s'])
            and row['rx_KB_s'] >= 0 and row['tx_KB_s'] >= 0 and row['monotonic_before_ns'] <= row['monotonic_after_ns'] for row in rates),
            'Independent NVML sequential rate observations invalid')
    inside = [row for row in rates if row['monotonic_before_ns'] >= window['certain_start_ns'] and row['monotonic_after_ns'] <= window['certain_end_ns']]
    return dict(physical_GPU=rank, UUID=plan['uuids'][rank], covered_update=covered,
        rank_boundary_window=window, clock_alignment=alignment, phases=phase_counters, measurement_metrics=metrics,
        capture_integrity=dict(single_pass=1, whole_guard0_discarded=True, all5_columns_online_final_exact=True,
            stopped_image_unchanged=True, raw_sample_count=len(samples), overflow=False, incomplete_trailing_samples=0),
        NVML_observations=dict(samples=len(rates), query_brackets_contained_in_update=len(inside),
            median_RX_KB_s=statistics.median(row['rx_KB_s'] for row in inside) if inside else None,
            median_TX_KB_s=statistics.median(row['tx_KB_s'] for row in inside) if inside else None,
            negotiated_generation_width=sorted({(row['negotiated_generation'], row['negotiated_width']) for row in rates}),
            integrated_bytes=None))


def analyze(job, cpu_plan):
    binding = cpu_plan['operation']
    require(binding is not None and set(binding) == {'job', 'manifest', 'plan', 'root_source_admission'}, 'Exact root GPU operation binding required')
    require(job == Path(binding['job']) and job.name == cpu_plan['job_label'], 'Exact original job directory required')
    recipe, launch, queue = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(job / 'job.json') == launch['job_sha256'] == binding['manifest']['sha256']
            and sha(binding['manifest']['path']) == binding['manifest']['sha256']
            and recipe == read(binding['manifest']['path']), 'Exact archived/root manifest binding differs')
    require(queue['reason'] == 'completed' and queue['exit_code'] == 0 and queue['timed_out'] is False
            and not queue.get('resource_violation') and 0 < queue['wall_seconds'] <= 180, 'Original bounded queue completion failed')
    require(binding['plan']['path'] == str(ADMITTED) and sha(ADMITTED) == binding['plan']['sha256'], 'Exact root GPU plan differs')
    plan = read(job / 'sources' / binding['plan']['sha256'])
    plan_contract(read(PREP), plan)
    require(plan['root_source_admission'] == binding['root_source_admission'], 'Exact GPU source review differs')
    closure = {**plan['source_sha256'], str(ADMITTED): binding['plan']['sha256'], str(PREP): sha(PREP)}
    require(recipe['source_sha256'] == launch['source_sha256'] == closure
            and recipe['gpus'] == launch['gpus'] == list(range(6)) and launch['uuids'] == plan['uuids']
            and recipe['kind'] == 'diagnostic' and recipe['diagnostic_timing'] is True and recipe['environment'] == {}
            and recipe['dispatch_allowed'] is True, 'All-six actual source/resource/diagnostic scope differs')
    for name, digest in closure.items():
        require(sha(job / 'sources' / digest) == digest, 'Actual archived source differs: ' + name)
    for name, value in plan['resources'].items():
        require(recipe[name] == value, 'Original resource differs: ' + name)
    require(launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == plan['uuids']
            and launch['environment']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
            and all(launch['environment'][key] == '4' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Actual original queue ordered UUID/math-thread contract differs')
    expected = [str(ROOT / 'benchmarks/.venv/bin/python'), plan['controller'], '--run', '--plan', str(ADMITTED), '--output', '{output}']
    actual = [value.replace('{output}', str(job / 'worker')) for value in expected]
    require(recipe['command'] == expected and launch['command'] == queue['command'] == actual,
            'Actual controller argv differs')
    controller = read(job / 'worker/pm/receipt.json')
    config = read(job / 'worker/pm_sync/config.json')
    result = read(job / 'worker/result.json')
    require(controller['schema'] == 'e2b_selected_AV_all6_PM_controller_receipt_v1'
            and controller['status'] == 'ALL6_CURRENT_AV_PM_DIAGNOSTIC_COMPLETED'
            and controller['trainer_exit_code'] == 0 and controller['collector_exit_codes'] == {str(i): 0 for i in range(6)}
            and controller['source_sha256'] == plan['source_sha256'] and controller['external_runtime_sha256'] == plan['external_runtime_sha256']
            and controller['plan_sha256'] == binding['plan']['sha256'] and controller['controller_PID'] == launch['pid']
            and controller['boot_id'] == launch['boot_id'] and controller['original_SFT_source_forks'] == 0
            and controller['Kineto_enabled'] is False and controller['wall_seconds'] <= 170
            and all(controller[key] is False for key in ('performance_evidence', 'quality_evidence', 'automatic_promotion', 'physics_limit_proven')),
            'Actual all-six current AV completion/source/controller epoch differs')
    for name, digest in controller['output_sha256'].items():
        require(Path(name).is_relative_to(job / 'worker') and sha(name) == digest, 'Retained raw output differs: ' + name)
    require(controller['trainer_command'] == command(ADMITTED, job / 'worker')
            and config['selected_plan'] == str(ADMITTED) and config['selected_plan_sha256'] == binding['plan']['sha256']
            and config['rank_adapter_sha256'] == plan['source_sha256'][plan['rank_adapter']]
            and config['controller_PID'] == launch['pid'] and config['trainer_PID'] == controller['trainer_PID']
            and config['worker_sha256'] == plan['source_sha256'][plan['sft_worker']]
            and config['output'] == str(job / 'worker') and config['uuids'] == plan['uuids'] and config['repetition'] == 1,
            'Actual controller/trainer/source/config binding differs')
    cores = sorted(launch['cores'])
    require(len(cores) == 26 and len(set(cores)) == 26
            and controller['trainer_cpu_cores'] == config['trainer_cpu_cores'] == cores[:24]
            and controller['collection_cpu_cores'] == config['collector_cpu_cores'] == cores[24:]
            and controller['peak_collection_RSS_bytes'] <= plan['PM']['collection_rss_bytes_max']
            and controller['peak_collection_CPU_seconds'] <= plan['PM']['collection_cpu_seconds_max']
            and controller['peak_native_RSS_bytes'] <= plan['PM']['native_training_rss_bytes_max'],
            'Original bounded/disjoint CPU and observed RSS/CPU budgets differ')
    lab = ROOT / 'grpo_workstation_lab/orchestration'
    lease_paths = {str(lab / 'lease.lock')} | {str(lab / 'gpu-leases' / (uuid + '.lock')) for uuid in plan['uuids']}
    require(set(controller['inherited_lease_paths_fds']) == lease_paths
            and all(type(value) is int and value >= 3 for value in controller['inherited_lease_paths_fds'].values()),
            'Actual controller queue-owned all-six inherited lease descriptors differ')
    for kind, key in (('ready', 'native_training_ready'), ('start', 'rank_starts'), ('stop', 'rank_stops')):
        retained = [read(job / f'worker/pm_sync/rank{i}.{kind}.json') for i in range(6)]
        require(retained == controller[key] and all(value['token'] == config['token'] and value['rank'] == i for i, value in enumerate(retained)),
                'Actual all-six rendezvous token/receipt differs')
    reference = plan['repeatability']['reference']
    require(sha(reference['path']) == reference['sha256'] == cpu_plan['reference']['sha256']
            and reference == cpu_plan['reference'], 'Actual qualified AV48 reference binding differs')
    trajectory = rows(result, read(reference['path']))
    sft = (job / 'sources' / plan['source_sha256'][plan['sft_worker']]).read_text()
    anchors, phase_anchors = boundary_lines(sft), phase_lines(sft)
    for rank in range(6):
        require(read(job / f'worker/rank{rank}.json') == result['per_rank'][rank], 'Actual full raw rank/result differs')
        witness = read(job / f'worker/AV-all6-PM-runtime-rank{rank}.json')
        require(witness['schema'] == 'e2b_selected_AV_all6_PM_rank_runtime_v1' and witness['rank'] == rank and witness['completed'] is True
            and witness['plan_sha256'] == binding['plan']['sha256'] and witness['entry_sha256'] == plan['source_sha256'][plan['rank_adapter']]
            and witness['original_SFT_source_sha256'] == plan['source_sha256'][plan['sft_worker']]
            and witness['original_SFT_source_forks'] == 0 and witness['original_SFT_delegations'] == 1
            and witness['controller_PID'] == config['controller_PID'] and witness['trainer_PID'] == config['trainer_PID']
            and witness['PID'] == controller['native_training_ready'][rank]['pid'] and witness['configure_calls'] == 1
            and witness['candidate_active'] is (rank in (0, 1, 5))
            and witness['cache_configuration'] == result['per_rank'][rank]['checkpoint_cache']
            and witness['CPU_affinity'] == cores[:24] and witness['capability'] == ([12, 0] if rank in (0, 1, 5) else [8, 9])
            and 'GPU-' + witness['UUID'].removeprefix('GPU-') == plan['uuids'][rank]
            and witness['actual_original_SFT_arguments'] == [v.replace('{output}', str(job / 'worker')) for v in plan['sft_arguments']]
            and witness['boundary']['completed'] is True and witness['boundary']['active'] is False and witness['boundary']['calls'] == 6
            and witness['boundary']['boundary_lines'] == anchors
            and witness['boundary']['phase_lines'] == {str(k): v for k, v in phase_anchors.items()}
            and witness['boundary']['original_main_filename'] == plan['sft_worker']
            and witness['NCCL_closed'] is True and witness['wall_seconds'] <= 150
            and all(witness[key] is True for key in ('original_configure_restored', 'BoardEnergy_snapshot_restored', 'loader_methods_restored'))
            and all(witness[key] is False for key in ('original_attention_arithmetic_changed', 'Kineto_enabled', 'performance_evidence', 'quality_evidence', 'automatic_promotion'))
            and witness['tensor_clones'] == witness['tensor_captures'] == 0, 'Actual current AV source/factory/restore/runtime differs')
        av = witness['cache_configuration'].get('attention_av_cache')
        require((av is not None) == (rank in (0, 1, 5)), 'Original architecture-specific AV route differs')
        if av is not None:
            require(av['counts']['saved_calls'] == av['counts']['reused_calls'] == len(av['records']) == 70,
                    'Two-pass AV cache count differs')
        require(max(row['peak_reserved_bytes'] for row in result['per_rank'][rank]['rows']) <= plan['resources']['max_gpu_memory_mib'][str(rank)] * 2**20,
                'Actual native CUDA memory exceeds original per-board cap')
    devices = [capture(job / f'worker/pm/gpu{i}', i, plan, controller, config) for i in range(6)]
    for rank in range(6):
        measured = result['per_rank'][rank]['rows'][1]
        start, stop = controller['rank_starts'][rank], controller['rank_stops'][rank]
        require(measured['energy']['seconds'] == stop['energy_monotonic_seconds'] - start['energy_monotonic_seconds'],
                'Actual update energy/counter boundary duration differs')
        events = bounded_jsonl(job / f'worker/pm_sync/rank{rank}.phases.jsonl')
        for index, phase in enumerate(('forward', 'backward')):
            require(len(measured['phase_energy'][phase]) == 1 and measured['phase_energy'][phase][0]['seconds']
                    == events[index * 2 + 1]['energy_monotonic_seconds'] - events[index * 2]['energy_monotonic_seconds'],
                    'Actual original per-example phase energy/counter boundary differs')
    return dict(schema='e2b_selected_AV_all6_PM_readout_v1', status='ACTUAL_CURRENT_AV_ALL6_CONTAINED_COUNTERS_ADMITTED',
        created_utc=datetime.now(timezone.utc).isoformat(), label=job.name, source_sha256=plan['source_sha256'],
        trajectory=trajectory, per_device=devices, simultaneous_all6_device_capture=True,
        physical_ceiling_proven=False, whole48_dram_GB_s=None, PCIe_wire_bytes=None,
        performance_evidence=False, quality_evidence=False, automatic_promotion=False,
        limits=['Certainly contained complete samples only; uncovered edge/gap bytes unknown.',
            'Devicewide bytes include retained graphics/native contexts; no idle subtraction.',
            'PCIe metrics have512-byte granularity; no wire bytes or cable-only attribution.',
            'Per-rank intervals need not have identical endpoints; no unaligned rate sum.',
            'Two-pass current update1 diagnosis does not qualify full48 bandwidth or physics limit.',
            'Diagnostic timing excluded from throughput, energy and training quality comparisons.'],
        evidence_sha256={str(p): sha(p) for p in (job / 'job.json', job / 'launch.json', job / 'receipt.json',
            job / 'worker/pm/receipt.json', job / 'worker/result.json', CPU_ADMITTED, ADMITTED, Path(__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}')
        return
    began = time.monotonic()
    require(args.plan and args.job and args.output and args.plan.resolve() == CPU_ADMITTED
            and not args.output.exists() and len(os.sched_getaffinity(0)) == 1
            and not os.environ.get('CUDA_VISIBLE_DEVICES'), 'Exact CPU1/noGPU/fresh output binding required')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original CPU110s readout bound')))
    signal.alarm(110)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    cpu, prepared = read(args.plan), read(CPU_PREP)
    require(cpu['default_off'] is False and cpu['dispatch_admitted'] is True
            and prepared['default_off'] is True and prepared['dispatch_admitted'] is False
            and set(cpu) - set(prepared) == {'root_source_admission'}, 'Exact root CPU source admission required')
    for key, value in prepared.items():
        if key not in ('default_off', 'dispatch_admitted', 'operation', 'source_sha256'):
            require(cpu[key] == value, 'Protected CPU field differs: ' + key)
    require(all(cpu['source_sha256'].get(k) == v for k, v in prepared['source_sha256'].items()), 'Frozen CPU source closure differs')
    review = cpu['root_source_admission']
    require(set(review) == {'path', 'sha256'} and cpu['source_sha256'].get(review['path']) == review['sha256'], 'Root CPU source review must be archived')
    for name, digest in cpu['source_sha256'].items():
        require(sha(name) == digest, 'Pinned CPU source changed: ' + name)
    report = analyze(args.job.resolve(), cpu)
    report['CPU_resources'] = dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic() - began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        GPU_calls=0, framework_imports=0, AS_bytes_max=2 * 2**30)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(status=report['status'], devices=len(report['per_device']), physics_limit_proven=False)))


if __name__ == '__main__':
    main()
