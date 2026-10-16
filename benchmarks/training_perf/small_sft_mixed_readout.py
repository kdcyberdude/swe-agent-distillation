"""Close mixed-arithmetic SFT evidence without crediting replay or padding."""
import argparse
import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('small_sft_evidence', HERE / 'small_sft_readout.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
require, sha = base.require, base.sha
WORK = 2590246697959424
GLOBAL_LAYERS = [4, 9, 14, 19, 24, 29, 34]
OFFLINE_READER_SHA = {
    'pm_byte_readout_v1.py': '5888a22e37bb31322c213de09c521cb1e7f6f26a0fe8f87a4a2bb21d56c8e16f',
    'sft_pm_prefix_readout_v5.py': '4f64954d3103cd74cc63bac92852bed47e26528bfdf3fcf8b04770ea84510737',
    'pm_pcie_calibration_readout_v1.py': '314e2086979a9f07c03b16b4c90e82448be3098c8100e3dad7bcf148b7eb6856',
}


class Evidence(base.Evidence):
    def read(self, path):
        path = Path(path).resolve()
        require(path.stat().st_size <= 64 * 2**20, 'Bounded closed metadata')
        self.verify(path)
        return json.loads(path.read_text(), parse_constant=lambda _: require(False, 'Nonfinite JSON'))


def validate_cache(completed, mlp, updates):
    cache = completed['attention_cache']
    require(cache['selected_layer_indices'] == GLOBAL_LAYERS and cache['max_output_bytes'] == 2000 * 2**20
            and cache['cached_forward_calls'] == cache['reused_forward_calls'] == 7 * (updates + 1)
            and cache['cached_output_bytes'] == 0
            and 0 < cache['peak_cached_output_bytes'] <= cache['max_output_bytes']
            and set(cache['layers']) == {str(i) for i in GLOBAL_LAYERS}
            and all(r['cached_forward_calls'] == r['reused_forward_calls'] == updates + 1
                    for r in cache['layers'].values()), 'Exactly once global attention cache')
    require(mlp['saved'] == mlp['reused'] == 35 * (updates + 1) and mlp['bytes'] == 0
            and mlp['max_bytes'] == 4 * 2**30 and 0 < mlp['peak_bytes'] <= mlp['max_bytes'],
            'Exactly once bounded MLP replay')


def validate_records(observer, rows, rank, useful):
    updates = len(rows) - 1
    group = observer['grouped_scope_size']
    records_per_update = 3 * math.ceil(35 / group) + 2 if group in (1, 3) else 0
    require(observer['rank'] == rank and observer['gpu_UUIDs'] == base.UUIDS
            and observer['native_measured_updates'] == updates
            and observer['actual_event_completion_bounds'] and observer['query_thread_stopped']
            and not observer['capture_disabled'] and not observer['run_failed']
            and observer['fine_observer_version'] == 3 and records_per_update > 0,
            'Complete actual CUDA observation')
    require([row['optimizer_step'] for row in rows[1:]] == list(range(1, updates + 1))
            and all(row['input_tokens'] == base.TOKENS[rank]
                    and math.isfinite(row['adapter_grad_norm']) and math.isfinite(row['global_loss_contribution'])
                    and row['allocator']['num_alloc_retries'] == row['allocator']['num_ooms'] == 0
                    for row in rows), 'Finite original optimizer trajectory without allocator failures')
    records = observer['records']
    require(len(records) == records_per_update * updates and observer['retained_event_count'] == 2 * records_per_update * updates,
            'All fine observer records retained')
    handles = [h for row in records for h in row['event_handles']]
    require(len(set(handles)) == len(handles) == 2 * records_per_update * updates, 'Unique immutable CUDA events')
    for update in range(1, updates + 1):
        current = [r for r in records if r['update'] == update]
        require(len(current) == records_per_update and all(type(r['useful_flops']) is int and r['useful_flops'] >= 0 for r in current)
                and sum(r['useful_flops'] for r in current) == useful,
                'Each update conserves original useful work')
    for row in records:
        require(row['gpu'] == rank and row['completed'] and row['time_bounds_verified'] and row['stream_join_verified']
                and all(type(row[k]) is int for k in ('start_ns_min', 'start_ns_max', 'end_ns_min', 'end_ns_max'))
                and observer['common_start_ns'] <= row['start_ns_min'] <= row['start_ns_max'] and row['end_ns_min'] <= row['end_ns_max']
                and row['start_ns_min'] < row['end_ns_max'], 'Actual conservative CUDA envelope')
    return updates


def quality(evidence, job, candidate, training_job):
    manifest, _, _ = evidence.job(job)
    score = evidence.read(job / 'worker/quality.json')
    paired = score['paired_repository_uncertainty']
    require(score['schema'] == 'sft_mfu_20261013_common_native_quality_v1'
            and score['fixture_sha256'] == base.HOLDOUT_SHA
            and not score['protected129task_evaluation_used']
            and not score['training_timing_includes_this_evaluation']
            and score['attention'] == 'original HF SDPA for every endpoint', 'Unchanged external common-native quality')
    require(manifest['command'][manifest['command'].index('--candidate-job') + 1] == training_job,
            'Quality endpoint training receipt join')
    scores = score['scores']
    control, actual = [scores[paired[k]] for k in ('native_label', 'candidate_label')]
    require(Path(actual['provenance']['state']).resolve() == candidate.resolve()
            and actual['provenance']['state_sha256'] == sha(candidate)
            and actual['provenance']['metadata_sha256'] == sha(candidate.with_suffix('.json'))
            and actual['provenance']['optimizer_step'] == control['provenance']['optimizer_step'] == 17,
            'Exact matched17 adapter checkpoints')
    for endpoint in (control, actual):
        require(endpoint['score']['real_examples'] == 44 and len(endpoint['score']['per_repo']) == 23
                and endpoint['score']['target_tokens'] == 2850 and endpoint['score']['padding_forward_calls'] == 0,
                'Same held-out examples, repository clusters and target tokens')
        evidence.verify(Path(endpoint['provenance']['state']), endpoint['provenance']['state_sha256'])
    require(paired['clusters'] == 23 and paired['draws'] == 10000 and paired['margin_nats_per_token'] == .01
            and paired['pilot_noninferiority_pass'] == (paired['upper95_nats_per_token'] <= .01)
            and paired['pilot_noninferiority_pass'], 'Prospective held-out noninferiority gate')
    statistics = base.archived(job, manifest, base.RESEARCH / 'analyze_sft_quality_pair_v1.py')
    recomputed = statistics.bootstrap(control['score']['per_repo'], actual['score']['per_repo'])
    require(all(paired[k] == v for k, v in recomputed.items()), 'Recomputed paired repository uncertainty')
    deltas = sorted((actual['score']['per_repo'][repo]['nll'] - control['score']['per_repo'][repo]['nll'], repo)
                    for repo in control['score']['per_repo'])
    return dict(upper95_delta_NLL=paired['upper95_nats_per_token'], observed_delta_NLL=paired['observed_NLL_delta'],
                native_NLL=control['score']['nll'], candidate_NLL=actual['score']['nll'],
                repository_delta_range=[deltas[0], deltas[-1]], passed=True)


def numerical(evidence, jobs, training):
    result = {}
    policy = dict(forward_relative_L2_max=.01, gradient_relative_L2_max=.02,
                  forward_max_error_over_reference_peak=.1, gradient_max_error_over_reference_peak=.2)
    for arch in ('sm89', 'sm120'):
        result[arch] = {}
        for kind in ('schedule', 'half-scale'):
            job = jobs / f'small-sft50-{kind}-{arch}-v1'
            manifest, _, _ = evidence.job(job)
            op = evidence.read(job / 'worker/result.json')
            require(all(op['policy'][k] == v for k, v in policy.items()), 'Prospectively fixed FP32 numerical policy')
            for name, digest in manifest['source_sha256'].items():
                if name in training['source_sha256']:
                    require(training['source_sha256'][name] == digest, 'Numerical/training shared source bytes')
            if kind == 'schedule':
                tile = 8 if arch == 'sm89' else 16
                require(op['passed'] and tile in op['passed_tiles'] and op['length'] >= 32000,
                        'Full32K streamed attention gate')
                comparisons = {k: op['comparisons'][k] for k in ('native_vs_FP32', str(tile) + '_vs_FP32')}
                require(set(comparisons[str(tile) + '_vs_FP32']) == {'Y', 'dQ', 'dK', 'dV'}, 'All attention input VJPs')
                metrics = [v for group in comparisons.values() for v in group.values()]
            else:
                require(set(op['cases']) == {'6144', '12288'}, 'Both actual MLP widths')
                metrics = []
                for case in op['cases'].values():
                    require(case['half1024']['passed'] and set(case['half1024']['comparisons']) == {'Y', 'dX'},
                            'Full32K frozen MLP forward and input VJP')
                    metrics.extend(case['half1024']['comparisons'].values())
            require(all(m['finite'] and m['passed'] for m in metrics), 'All original numerical gates')
            require(op['GPU_UUID'] in [base.UUIDS[i] for i in ((2, 3, 4) if arch == 'sm89' else (0, 1, 5))], 'Actual GPU architecture group')
            result[arch][kind] = dict(passed=True, maximum_relative_L2=max(m['relative_L2'] for m in metrics))
    return result


def precision_work(row, rank, tokens, group=3):
    """BF16-equivalent useful work; FP16 fullaccum has its own higher peak."""
    fp16 = row['useful_flops'] if row['unit'].startswith('small_original_mlp_VJP_group_') else 0
    if row['unit'].startswith('small_original_forward_layers_'):
        first = int(row['unit'].rsplit('_', 1)[1])
        # The final20 KV-shared layers have double-wide MLPs, independently of attention type.
        fp16 = sum(6 * tokens * 1536 * (6144 if i < 15 else 12288) for i in range(first, min(first + group, 35)))
    require(type(fp16) is int and 0 <= fp16 <= row['useful_flops'], 'Exact useful FP16 MLP work, no replay credit')
    ratio = Fraction(1, 2) if rank in (0, 1, 5) else Fraction(1652, 3303)
    return Fraction(row['useful_flops']) - fp16 * (1 - ratio), fp16


def build(run, job, seed7_job, seed11_job, seed11_candidate):
    run, job, seed7_job, seed11_job, seed11_candidate = map(lambda p: Path(p).resolve(),
        (run, job, seed7_job, seed11_job, seed11_candidate))
    evidence = Evidence()
    manifest, launch, _ = evidence.job(job)
    command = manifest['command']
    entry_groups = {'small_sft50_sustained_controller_v6.py': 3,
                    'small_sft50_sustained_controller_v7.py': 1,
                    'small_sft50_sustained_controller_v8.py': 1}
    require(command[command.index('--output') + 1] == str(run) and '--screen-updates' not in command
            and Path(command[1]).name in entry_groups, 'Exact strict600 entrypoint')
    require(manifest['gpus'] == list(range(6)) and launch['uuids'] == base.UUIDS, 'Exclusive original six GPUs')
    measurement, native, controller = [evidence.read(run / n) for n in ('measurement.json', 'result.json', 'sustained-receipt.json')]
    require(controller['passed'] and controller['complete_measurement'] and controller['trainer_exit_code'] == 0
            and controller['collector_exit_codes'] == {str(i): 0 for i in range(6)} and controller['snapshot_update17']
            and not controller['screen_updates'], 'Successful full600 training and all collector closures')
    require(native['inputs_sha256'] == base.INPUT_SHA and native['useful_model_training_flops_estimate'] == WORK
            and native['world_size'] == 6 and native['lora_rank'] == 32 and native['lora_alpha'] == 64
            and native['precision'] == 'BF16' and native['trajectory'] and not native['diagnostic_timing'],
            'Original useful workload and BF16 stored state')
    # These readers execute pinned bytes; their unchanged imports must also match.
    for name in ('small_sft50_counter_windows.py', 'small_sft20_counter_windows.py', 'pm_byte_readout_v1.py', 'sft_pm_prefix_readout_v5.py', 'pm_pcie_calibration_readout_v1.py', 'small_sft20_pm_strict.py'):
        path = HERE / 'research' / name
        # Early runs pinned the collector and top-level readers, omitting these
        # three offline stdlib imports. Close them with explicit analysis pins;
        # later admissions archive the same bytes with their runtime sources.
        expected = manifest['source_sha256'].get(str(path), OFFLINE_READER_SHA.get(name))
        require(expected is not None, 'Pinned offline counter reader import required')
        evidence.verify(path, expected)
    sys.path.insert(0, str(HERE / 'research'))
    spec = importlib.util.spec_from_file_location('closed_counter_prefix', HERE / 'research/small_sft50_counter_windows.py')
    counter_reader = importlib.util.module_from_spec(spec);spec.loader.exec_module(counter_reader)
    reader = base.archived(job, manifest, base.RESEARCH / 'baseline32k-inference600-observer-v1.py')
    clocks, ranks, observers = [], [], []
    require(sum(r['arithmetic']['useful_model_training_flops_estimate'] for r in native['per_rank']) == WORK
            and len({r['initial_adapter_sha256'] for r in native['per_rank']}) == 1, 'Original arithmetic and common initialization')
    for rank in range(6):
        observer = evidence.read(run / f'rank{rank}.observer.json');observers.append(observer)
        require(observer['capture_complete'] and observer['grouped_scope_size'] == entry_groups[Path(command[1]).name],
                'Complete600 capture with the source-pinned bracket granularity on each GPU')
        report = next(r for r in native['per_rank'] if r['rank'] == rank)
        updates = validate_records(observer, report['rows'], rank, report['arithmetic']['useful_model_training_flops_estimate'])
        validate_cache(evidence.read(run / f'rank{rank}.runner-complete.json'), evidence.read(run / f'rank{rank}.mlp-replay.json'), updates)
        clocks.append((observer['ingress']['start_ns'], observer['ingress']['utc_ns']))
        ranks.append(dict(rank=rank, updates=updates, records=len(observer['records']),
                          peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in report['rows'])))
    require(len(set(clocks)) == len({r['updates'] for r in ranks}) == 1, 'Shared ingress and distributed update count')
    start, utc = clocks[0]
    from datetime import datetime, timezone
    require(datetime.fromisoformat(measurement['useful_FLOPs']['t0_UTC']) == datetime.fromtimestamp(utc / 1e9, timezone.utc), 'Actual UTC clock join')
    token = evidence.read(run / 'pm_sync/config.json')['token']
    require(evidence.read(run / 'pm_sync/release.json') == dict(token=token, status='ready')
            and all(o['ingress']['token'] == token and o['ingress']['waits_included'] for o in observers), 'Actual collector release and ingress waits')
    require(measurement['common600'] == dict(start_ns=start, end_ns=start + 600_000_000_000, ingress_waits_included=True), 'Exact common600')
    minute = reader.MinuteFlops(t0=start / 1e9, t0_UTC=measurement['useful_FLOPs']['t0_UTC'], geometries={}, active_gpus=list(range(6)))
    for observer in observers:
        for row in observer['records']:
            minute.add_work(dict(row, host_begin=row['start_ns_min'] / 1e9, host_completed=row['end_ns_max'] / 1e9), useful_flops=row['useful_flops'])
    bounds = minute.finish(observed_end=min(o['observed_end_ns'] for o in observers) / 1e9, capture_complete=True, threshold_pct=50)
    require(bounds['complete600_capture'] and bounds['full_six_peak_TFLOPS'] == 1124.1 and all(bounds[k] == measurement['useful_FLOPs'][k] for k in
            ('whole', 'windows', 'records', 'unplaced_records', 'nominal_peak_TFLOPS', 'full_six_peak_TFLOPS')), 'Recomputed conservative useful MFU')
    normalized = []
    fp16_total = 0
    for upper in (False, True):
        meter = reader.MinuteFlops(t0=start / 1e9, t0_UTC=measurement['useful_FLOPs']['t0_UTC'], geometries={}, active_gpus=list(range(6)))
        for rank, observer in enumerate(observers):
            for row in observer['records']:
                equivalent, fp16 = precision_work(row, rank, base.TOKENS[rank], observer['grouped_scope_size'])
                if not upper:fp16_total += fp16
                meter.add_work(dict(row, host_begin=row['start_ns_min'] / 1e9, host_completed=row['end_ns_max'] / 1e9),
                               useful_flops=math.ceil(equivalent) if upper else math.floor(equivalent))
        normalized.append(meter.finish(observed_end=min(o['observed_end_ns'] for o in observers) / 1e9, capture_complete=True, threshold_pct=50))
    precision_bounds = dict(scope='Precision-normalized useful efficiency estimate, using published dense FP16/FP16acc peaks419TF/s on5090 and330.3TF/s on4090 versus209.5/165.2BF16/FP32acc. Original model work never gains replay/padding credit.',
        sources=['https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47'],
        whole_lower_pct=normalized[0]['whole']['full_six_hardware']['MFU_lower_pct'],
        whole_upper_pct=normalized[1]['whole']['full_six_hardware']['MFU_upper_pct'],
        minute_lower_pct=[w['full_six_hardware']['MFU_lower_pct'] for w in normalized[0]['windows']],
        minute_upper_pct=[w['full_six_hardware']['MFU_upper_pct'] for w in normalized[1]['windows']],
        useful_FP16_fraction=fp16_total / (updates * WORK))
    whole = bounds['whole']['full_six_hardware'];windows = [w['full_six_hardware'] for w in bounds['windows']]
    require(len(windows) == 10, 'All ten minute windows retained')
    milestone = all(w['MFU_lower_pct'] > 50 for w in [whole, *windows])
    require(controller['all_windows_over_50_pct'] == milestone, 'Truthful conservative milestone status')
    counters = [counter_reader.counter_windows(run / 'pm' / f'gpu{i}', i, gpu, start) for i, gpu in enumerate(base.UUIDS)]
    require(counters == measurement['counters'] and all(w['full_window_counter_coverage'] for c in counters for w in c['windows']), 'Recomputed common600 DRAM/PCIe counters')
    energy_reader = base.archived(job, manifest, base.RESEARCH / 'sft_mfu_20261013/energy_windows.py')
    energy = energy_reader.readout(run / 'board-energy.jsonl', base.UUIDS, start)
    require(json.loads(json.dumps(energy, allow_nan=False)) == measurement['energy']
            and len(energy['windows']) == 11, 'Recomputed common600 board energy')
    evidence.verify(run / 'board-energy.jsonl')
    for i in range(6):
        for name in ('capture.jsonl', 'counter-image.bin', 'counter-image-before-final.bin'):
            evidence.verify(run / 'pm' / f'gpu{i}' / name)
    from safetensors.torch import load_file
    reference = load_file(str(evidence.verify(run / 'rank2.training-state.safetensors')))
    updates = ranks[0]['updates']
    require({float(v.item()) for k, v in reference.items() if 'step' in k} == {float(updates)}, 'Native Adam step state')
    for rank in range(6):
        state = load_file(str(evidence.verify(run / f'rank{rank}.training-state.safetensors')))
        metadata = evidence.read(run / f'rank{rank}.training-state.json')
        require(len(metadata['parameter_names']) == 100 and set(state) == set(reference)
                and all(v.isfinite().all() and v.equal(reference[k]) for k, v in state.items()), 'Finite identical adapter/Adam replicas')
    snapshot = evidence.read(run / 'update17/snapshot.json')
    require(snapshot['optimizer_step'] == 17 and snapshot['rank'] == 2 and snapshot['inside_measured_optimizer_interval']
            and snapshot['additional_collectives'] == 0, 'Measured exact update17 snapshot')
    for name, digest in snapshot['files_sha256'].items():evidence.verify(run / 'update17' / name, digest)
    for path in (Path(__file__), HERE / 'small_sft_mixed_run.py'):evidence.verify(path)
    quality7 = quality(evidence, seed7_job, run / 'update17/rank2.training-state.safetensors', manifest['label'])
    quality11 = quality(evidence, seed11_job, seed11_candidate, 'small-sft50-scheduled-seed11-candidate17-v1')
    numeric = numerical(evidence, job.parent, manifest)
    return dict(qualified_50pct_BF16_reference_sustained_mfu=milestone,
                all_ten_minutes_over_50pct=all(w['MFU_lower_pct'] > 50 for w in windows),
                arithmetic='BF16 stored weights/adapters and boundaries; frozen MLP FP16 accumulation with1024 gradient scaling; attention BF16/FP32; scheduled2048-query global attention; original BF16 reference peak1124.1TF/s',
                precision_normalized_efficiency=precision_bounds, common600=measurement['common600'], MFU_whole=whole, MFU_minutes=windows,
                lowest_minute_MFU_lower_pct=min(w['MFU_lower_pct'] for w in windows), measured_loop=native['measured_loop'],
                useful_flops_per_update=WORK, energy_common600=next(w for w in energy['windows'] if w['index'] is None),
                counters_common600=[c['windows'][-1] for c in counters], ranks=ranks,
                matched17_external_NLL={'seed7': quality7, 'seed11': quality11}, numerical_both_GPU_types=numeric,
                source_archives_verified=len(manifest['source_sha256']), evidence_sha256=evidence.hashes,
                scope='Strict throughput with matched17 external NLL pilots; convergence and SWE repair quality remain unqualified.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'job', 'seed7-job', 'seed11-job', 'seed11-candidate', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    result = build(a.run, a.job, a.seed7_job, a.seed11_job, a.seed11_candidate)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False);f.write('\n')
    print(json.dumps({k: result[k] for k in ('qualified_50pct_BF16_reference_sustained_mfu', 'MFU_whole', 'lowest_minute_MFU_lower_pct')}))
