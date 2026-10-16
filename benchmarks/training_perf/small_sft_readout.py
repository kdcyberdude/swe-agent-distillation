"""Closed small-SFT600 evidence join; bounds and qualification scopes stay separate."""
import hashlib
import json
import math
import os
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
PERF = Path('benchmarks/training_perf')
RESEARCH = PERF / 'research'
TOKENS = [32140, 32101, 32212, 32142, 32078, 32157]
UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
         'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
         'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']
INPUT_SHA = '0c50d3602c63a73c8cca7c553625e6e307a3e71f2c24b6c14e5571e1b87d6fac'
HOLDOUT_SHA = '0a1e3ca8ed0cf056c3a24fa1baeef7e36025ffb4c15977f548f969da6a47cd49'
NATIVE17_SHA = '39b787265127976b52968b987a2a2069897f4717cb460e6711573d8171978969'
HYBRID_V1_SHA = '0127640645e28f37a2ed12d41dd2282e435e9a3ab0f40b4897ff8b71c932d024'
HYBRID_V2_SHA = '3a7886650a3edab2b28092ab0e4d934ce6ccf607443c543bbe6d7332d7cf37d4'
CACHE_SHA = '18b28891cf1d521ad3bcd22fc7dd771e9038264a5e2ad7a96e7c3691882d940f'
CACHE_LAYERS = [15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class Evidence:
    def __init__(self):
        self.hashes = {}

    def verify(self, path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        require(expected is None or digest == expected, 'Artifact hash changed: ' + str(path))
        self.hashes[str(path)] = digest
        return path

    def read(self, path):
        path = Path(path).resolve()
        require(path.is_file() and path.stat().st_size <= 8 * 2**20, 'Missing/oversized metadata: ' + str(path))
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        require(str(path) not in self.hashes or self.hashes[str(path)] == digest, 'Metadata changed during read')
        self.hashes[str(path)] = digest
        return json.loads(payload, parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))

    def job(self, directory):
        directory = Path(directory).resolve()
        queue = (ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs').resolve()
        require(directory.is_relative_to(ROOT) or directory.is_relative_to(queue),
                'Queue evidence must be ROOT-local or in its configured artifact queue')
        manifest, launch, receipt = [self.read(directory / name) for name in ('job.json', 'launch.json', 'receipt.json')]
        require(receipt['exit_code'] == 0 and not receipt.get('timed_out') and receipt.get('finished_utc')
                and manifest['label'] == launch.get('label', manifest['label']) == receipt['label']
                and launch['job_sha256'] == self.hashes[str(directory / 'job.json')]
                and manifest['source_sha256'] == launch['source_sha256']
                and manifest['gpus'] == launch['gpus'], 'Closed successful queue/source identity required')
        for name, digest in manifest['source_sha256'].items():
            require(Path(name).is_absolute() and Path(name).is_relative_to(ROOT)
                    and len(digest) == 64, 'ROOT-local source pin required')
            self.verify(directory / 'sources' / digest, digest)
        return manifest, launch, receipt


def archived(job, manifest, relative):
    """Use the closed job's exact stdlib reader, independent of today's sources."""
    path = Path(job) / 'sources' / manifest['source_sha256'][str(ROOT / relative)]
    module = ModuleType('small_sft_archived_' + path.name)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    return module


def build(run, job, operation, quality, *, quality_job):
    run, job, operation, quality = map(lambda path: Path(path).resolve(), (run, job, operation, quality))
    evidence = Evidence()
    manifest, launch, queue = evidence.job(job)
    require(manifest['kind'] == 'performance' and manifest['gpus'] == list(range(6))
            and launch['uuids'] == UUIDS, 'Exclusive six physical training GPUs')
    command = queue['command']
    require(command[command.index('--output') + 1] == str(run) and '--fine-observer' in command
            and '--attention-cache' in command and '--screen-updates' not in command
            and command[command.index('--candidate') + 1] == 'hybrid', 'Explicit hybrid cached full600 run')
    fixture_path = str(ROOT / RESEARCH / 'e2b-sft-32k-context-resume-20261011-long-e2b-v1.json')
    require(manifest['source_sha256'][fixture_path] == INPUT_SHA, 'Exact retained training fixture archive')
    trained_sources = {str(ROOT / RESEARCH / 'sft_mfu_20261013/hybrid_attention_v2.py'): HYBRID_V2_SHA,
                       str(ROOT / RESEARCH / 'sft_mfu_20261013/attention_cache.py'): CACHE_SHA}
    require(all(manifest['source_sha256'].get(name) == digest for name, digest in trained_sources.items()),
            'Exactly the qualified hybridv2 and SAC16 implementations trained')
    controller, measurement, native = [evidence.read(run / name) for name in
                                      ('sustained-receipt.json', 'measurement.json', 'result.json')]
    require(controller['passed'] and controller['complete_measurement'] and not controller.get('screen_updates')
            and controller['trainer_exit_code'] == 0
            and controller['collector_exit_codes'] == {str(rank): 0 for rank in range(6)}
            and measurement['complete_measurement'], 'Completed full600 trainer/collector measurement')
    require(native['workload'] == 'SFT' and native['model'] == 'e2b' and native['precision'] == 'BF16'
            and native['world_size'] == 6 and native['lora_rank'] == 32 and native['lora_alpha'] == 64
            and native['uuids'] == UUIDS and native['inputs_sha256'] == INPUT_SHA
            and native['trajectory'] and not native['diagnostic_timing'], 'Original rank32 BF16 natural32K SFT identity')
    require(len(native['per_rank']) == 6 and {row['rank'] for row in native['per_rank']} == set(range(6)), 'Exactly six native rank reports')
    observers = [evidence.read(run / f'rank{rank}.observer.json') for rank in range(6)]
    scopes = {(value['fine_observer_version'], value['grouped_scope_size']) for value in observers}
    require(len(scopes) == 1 and next(iter(scopes)) in {(2, 5), (3, 2)}, 'One supported actual observer grouping')
    _, group_size = next(iter(scopes))
    records_per_update = 2 + 3 * ((35 + group_size - 1) // group_size)
    clocks = {(value['ingress']['start_ns'], value['ingress']['utc_ns'], value['ingress']['token']) for value in observers}
    require(len(clocks) == 1, 'One actual acknowledged ingress clock')
    start, utc, token = next(iter(clocks))
    require(type(start) is int and type(utc) is int and token, 'Integer actual ingress clock witnesses')
    require(evidence.read(run / 'pm_sync/config.json')['token'] == token
            and evidence.read(run / 'pm_sync/release.json') == dict(token=token, status='ready'), 'Actual collector release identity')
    common = measurement['common600']
    require(common['start_ns'] == start and common['end_ns'] == start + 600_000_000_000
            and common['ingress_waits_included'], 'Exact common600 measurement boundaries')
    work = measurement['useful_FLOPs']
    reader = archived(job, manifest, RESEARCH / 'baseline32k-inference600-observer-v1.py')
    minute = reader.MinuteFlops(t0=start / 1e9, t0_UTC=work['t0_UTC'], geometries={}, active_gpus=list(range(6)))
    from datetime import datetime, timezone
    require(datetime.fromisoformat(work['t0_UTC']) == datetime.fromtimestamp(utc / 1e9, timezone.utc), 'Actual common UTC clock')
    updates = []
    for rank, value in enumerate(observers):
        report = next(row for row in native['per_rank'] if row['rank'] == rank)
        rows = report['rows']
        count = len(rows) - 1
        updates.append(count)
        runner = evidence.read(run / f'rank{rank}.runner.json')
        completed = evidence.read(run / f'rank{rank}.runner-complete.json')
        require(runner['rank'] == completed['rank'] == rank and runner['candidate'] == completed['candidate'] == 'hybrid'
                and runner['attention_cache'] and runner['fine_observer'] and not runner.get('screen_updates')
                and all(runner['source_sha256'].get(name) == digest for name, digest in trained_sources.items()),
                'Every worker loaded the exact qualified implementation')
        cache = completed['attention_cache']
        expected_calls = 16 * (count + 1)  # Includes the unchanged warmup.
        require(cache['selected_layer_indices'] == CACHE_LAYERS and cache['max_output_bytes'] == 2300 * 2**20
                and cache['cached_output_bytes'] == 0
                and cache['cached_forward_calls'] == cache['reused_forward_calls'] == expected_calls
                and type(cache['peak_cached_output_bytes']) is int and 0 < cache['peak_cached_output_bytes'] <= cache['max_output_bytes']
                and cache['saved_output_bytes_total'] >= cache['peak_cached_output_bytes']
                and set(cache['layers']) == {str(index) for index in CACHE_LAYERS}
                and all(row['cached_forward_calls'] == row['reused_forward_calls'] == count + 1 for row in cache['layers'].values()),
                'Every selected SAC16 output consumed once within the2300MiB bound')
        require(17 <= count <= 4096 // (2 * records_per_update) and value['rank'] == rank and value['gpu_UUIDs'] == UUIDS
                and value['native_measured_updates'] == count and value['capture_complete']
                and value['actual_event_completion_bounds'] and value['query_thread_stopped']
                and not value['capture_disabled'] and not value['run_failed'] and value['fine_observer']
                and type(value['observed_end_ns']) is int and value['observed_end_ns'] >= common['end_ns']
                and value['ingress']['before_ns'] <= value['ingress']['after_ns']
                and [row['optimizer_step'] for row in rows[1:]] == list(range(1, count + 1))
                and all(row['input_tokens'] == TOKENS[rank] and finite(row['adapter_grad_norm'])
                        and finite(row['global_loss_contribution']) for row in rows), 'Complete finite native Adam/observer trajectory')
        records = value['records']
        require(len(records) == records_per_update * count and value['retained_event_count'] == 2 * records_per_update * count
                and all(row['records_expected'] == records_per_update for row in value['per_update_useful_conservation'])
                and [row['update'] for row in value['per_update_useful_conservation']] == list(range(1, count + 1)),
                'Every fine observer update captured')
        handles = [handle for row in records for handle in row['event_handles']]
        require(len(handles) == len(set(handles)) == 2 * records_per_update * count, 'Distinct immutable CUDA event handles')
        expected = report['arithmetic']['useful_model_training_flops_estimate']
        require(type(expected) is int and expected > 0, 'Positive original useful arithmetic')
        for update in range(1, count + 1):
            current = [row for row in records if row['update'] == update]
            require(len(current) == records_per_update and all(type(row['useful_flops']) is int and row['useful_flops'] >= 0 for row in current)
                    and sum(row['useful_flops'] for row in current) == expected, 'Per-update useful conservation')
        for row in records:
            require(row['gpu'] == rank and row['completed'] and row['time_bounds_verified'] and row['stream_join_verified']
                    and all(type(row[key]) is int for key in ('start_ns_min', 'start_ns_max', 'end_ns_min', 'end_ns_max'))
                    and start <= row['start_ns_min'] <= row['start_ns_max']
                    and row['end_ns_min'] <= row['end_ns_max'] and row['start_ns_min'] < row['end_ns_max'], 'Actual conservative CUDA envelopes')
            minute.add_work(dict(row, host_begin=row['start_ns_min'] / 1e9, host_completed=row['end_ns_max'] / 1e9), useful_flops=row['useful_flops'])
    require(len(set(updates)) == 1, 'Matching distributed update count')
    observed_end = min(value['observed_end_ns'] for value in observers)
    recomputed = minute.finish(observed_end=observed_end / 1e9, capture_complete=True, threshold_pct=10)
    require(recomputed['complete600_capture'] and all(work[key] == recomputed[key] for key in
            ('whole', 'windows', 'records', 'unplaced_records', 'nominal_peak_TFLOPS', 'full_six_peak_TFLOPS')), 'Retained useful bounds match actual records')
    for rank, device in enumerate(measurement['counters']):
        require(device['gpu'] == rank and device['UUID'] == UUIDS[rank] and device['integrity_passed']
                and [row['index'] for row in device['windows']] == [*range(10), None], 'All rank/UUID counter windows')
        evidence.verify(run / 'pm' / f'gpu{rank}' / 'capture.jsonl', device['capture_sha256'])
        for window in device['windows']:
            seconds = 600 if window['index'] is None else 60
            require(window['seconds'] == seconds and window['full_window_counter_coverage'], 'Same-window byte coverage')
            for column in range(3):
                lo, hi = (window['DRAM_PCIe_read_write_bytes_' + edge][column] for edge in ('lower', 'upper'))
                require(finite(lo) and finite(hi) and 0 <= lo <= hi
                        and window['DRAM_PCIe_read_write_GB_s_lower'][column] == lo / (seconds * 1e9)
                        and window['DRAM_PCIe_read_write_GB_s_upper'][column] == hi / (seconds * 1e9), 'Finite byte/rate bound conservation')
    require(len(measurement['counters']) == 6, 'Six captured devices')
    energy_reader = archived(job, manifest, RESEARCH / 'sft_mfu_20261013/energy_windows.py')
    evidence.verify(run / 'board-energy.jsonl')
    energy = energy_reader.readout(run / 'board-energy.jsonl', UUIDS, start)
    require(measurement['energy'] == json.loads(json.dumps(energy)), 'Same-window bracketed energy bounds')
    performance_pass = all(row['MFU_lower_pct'] > 10 for row in [work['whole']['full_six_hardware'],
                              *[window['full_six_hardware'] for window in work['windows']]])
    require(measurement['all_windows_over_10_pct'] == controller['all_windows_over_10_pct'] == performance_pass,
            'Strict whole/every-minute10% gate agrees')
    op_manifest, _, op_queue = evidence.job(operation.parent.parent)
    require(op_queue['command'][op_queue['command'].index('--output') + 1] == str(operation.parent), 'Operation output/queue join')
    op = evidence.read(operation)
    require(op['schema'] == 'sft_mfu_20261013_early_attention_probe_v1'
            and op['hybrid_source'] == str(ROOT / RESEARCH / 'sft_mfu_20261013/hybrid_attention.py')
            and op_manifest['source_sha256'][op['hybrid_source']] == op['hybrid_source_sha256'] == HYBRID_V1_SHA,
            'Exact retained hybridv1 operation source join')
    operation_pass = op['native_vs_captured_output']['finite'] and op['native_vs_captured_output']['passed']
    for family in ('native_vs_FP32', 'native_forward_window_backward_vs_FP32', 'native_forward_window_backward_vs_native'):
        require(set(op['comparisons'][family]) == {'Y', 'dQ', 'dK', 'dV'}, 'Forward and all original input VJPs screened')
        operation_pass = operation_pass and all(row['finite'] and row['passed'] for row in op['comparisons'][family].values())
    require(op['per_family_pass']['native_forward_window_backward'] == bool(operation_pass), 'Operation gate consistency')
    quality_manifest, _, quality_queue = evidence.job(quality_job)
    require(quality_queue['command'][quality_queue['command'].index('--output') + 1] == str(quality.parent), 'Quality output/queue join')
    score = evidence.read(quality)
    require(score['schema'] == 'sft_mfu_20261013_common_native_quality_v1' and score['fixture_sha256'] == HOLDOUT_SHA
            and not score['protected129task_evaluation_used'] and not score['training_timing_includes_this_evaluation'], 'Sealed external pilot quality only')
    require(quality_manifest['source_sha256'][str(ROOT / RESEARCH / 'sft_mfu_20261013/quality_score.py')] == score['source_sha256']
            and quality_manifest['source_sha256'][str(ROOT / RESEARCH / 'sft_quality_nll_v1.py')] == score['scorer_sha256']
            and quality_manifest['source_sha256'][str(ROOT / RESEARCH / 'sft-quality-preparation-v1/sft_quality_holdout44_v1.json')] == HOLDOUT_SHA,
            'Archived common-native scorer and sealed holdout source join')
    paired = score['paired_repository_uncertainty']
    actual, control = [score['scores'][paired[key]] for key in ('candidate_label', 'native_label')]
    expected_state = run / 'update17/rank2.training-state.safetensors'
    native_state = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT600-original-query600-v2/worker/rank2.training-state.safetensors'
    require(Path(actual['provenance']['state']).resolve() == expected_state and Path(control['provenance']['state']).resolve() == native_state
            and actual['provenance']['optimizer_step'] == control['provenance']['optimizer_step'] == 17
            and control['provenance']['state_sha256'] == NATIVE17_SHA, 'Matched Adam17 states from this run and sealed native control')
    for item in (actual, control):
        provenance = item['provenance']
        label = paired['candidate_label'] if item is actual else paired['native_label']
        require(label + '=' + provenance['state'] in quality_queue['command'], 'Scored state appears in actual queue command')
        state = evidence.verify(provenance['state'], provenance['state_sha256'])
        evidence.verify(state.with_suffix('.json'), provenance['metadata_sha256'])
        require(finite(item['score']['nll']), 'Finite common native heldout NLL')
    require(quality_manifest['source_sha256'][str(native_state)] == NATIVE17_SHA, 'Native quality state archive pin')
    snapshot = evidence.read(run / 'update17/snapshot.json')
    require(snapshot['rank'] == 2 and snapshot['optimizer_step'] == 17 and snapshot['inside_measured_optimizer_interval']
            and snapshot['files_sha256'][expected_state.name] == actual['provenance']['state_sha256'], 'Measured update17 export join')
    upper = paired['upper95_nats_per_token']
    require(finite(upper) and paired['margin_nats_per_token'] == .01
            and math.isclose(paired['observed_NLL_delta'], actual['score']['nll'] - control['score']['nll'], abs_tol=1e-12)
            and paired['pilot_noninferiority_pass'] == (upper <= .01), 'Matched pilot uncertainty/noninferiority gate')
    legacy_work = dict(work, whole=work['whole']['full_six_hardware'],
                       windows=[dict(row, full_six=row['full_six_hardware']) for row in work['windows']])
    return dict(schema='small_sft_closed600_readout_v1', label=manifest['label'], native_runtime_complete=True,
        observer_capture_complete=True, common600=dict(common, observed_end_ns=observed_end, actual_all6_ingress=True),
        useful_FLOPs=legacy_work, original_measurement=measurement, counters=measurement['counters'], energy=measurement['energy'],
        ingress_witnesses=[value['ingress'] for value in observers], updates=updates[0],
        native_metadata={key: value for key, value in native.items() if key != 'per_rank'},
        performance_milestone_over10_qualified=performance_pass, operation_numerical_qualified=bool(operation_pass),
        matched_update17_heldout_pilot_pass=paired['pilot_noninferiority_pass'], training_quality_qualified=False,
        convergence_qualified=False, equivalent_quality_time_energy_qualified=False,
        quality_scope=score['quality_scope'], numerical_scope='Retained local attention operation FP32/native screen; not a full-model arithmetic oracle.',
        numerical_reuse_basis='Pinned v2 changes mask retention only; ATen forward/backward match pinned v1. Exact v2/cache pins and per-rank SAC16 consumption verified.',
        heldout_quality=dict(update=17, native_nll=control['score']['nll'], candidate_nll=actual['score']['nll'],
                             paired_repository_uncertainty=paired),
        qualification_receipts=dict(operation=str(operation), quality=str(quality)), artifact_sha256=evidence.hashes)


def publish(destination, run, job, operation, quality, *, quality_job):
    destination = Path(destination).resolve()
    require(destination.is_relative_to(ROOT), 'Published readout must be ROOT-local')
    result = build(run, job, operation, quality, quality_job=quality_job)
    payload = json.dumps(result, indent=2, allow_nan=False).encode() + b'\n'
    require(len(payload) <= 4 * 2**20, 'Published readout exceeds4MiB')
    # Refuse changed inputs and publication races; never replace retained evidence.
    for name, digest in result['artifact_sha256'].items():
        require(sha(name) == digest, 'Evidence changed before publication: ' + name)
    temporary = destination.with_name(destination.name + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(payload)
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    return result
