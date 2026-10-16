"""Closed evidence identity and temporal boundaries must survive publication."""
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.training_perf import small_sft_readout as readout

REAL_ROOT = readout.ROOT


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_job(root, label, sources, command, gpus):
    job = root / 'jobs' / label
    pins = {}
    for name, payload in sources.items():
        digest = hashlib.sha256(payload).hexdigest()
        pins[str(root / name)] = digest
        (job / 'sources').mkdir(parents=True, exist_ok=True)
        (job / 'sources' / digest).write_bytes(payload)
    manifest = dict(label=label, kind='performance' if len(gpus) == 6 else 'diagnostic',
                    gpus=gpus, command=command, source_sha256=pins)
    write(job / 'job.json', manifest)
    write(job / 'launch.json', dict(gpus=gpus, uuids=readout.UUIDS, source_sha256=pins,
                                   job_sha256=readout.sha(job / 'job.json')))
    write(job / 'receipt.json', dict(label=label, exit_code=0, timed_out=False,
                                   finished_utc='2026-10-13T00:00:00Z', command=command))
    return job


def test_evidence_accepts_configured_queue_symlink_and_rejects_other_artifacts(tmp_path, monkeypatch):
    root, artifacts = tmp_path / 'root', tmp_path / 'nvme'
    root.mkdir()
    artifacts.mkdir()
    monkeypatch.setattr(readout, 'ROOT', root)
    job = make_job(root, 'closed', {Path('worker.py'): b'closed source'}, ['python', 'worker.py'], [2])
    destination = artifacts / 'training_perf/gpu_queue/jobs/closed'
    destination.parent.mkdir(parents=True)
    job.rename(destination)
    (root / 'benchmarks').mkdir()
    (root / 'benchmarks/results').symlink_to(artifacts, target_is_directory=True)
    manifest, _, _ = readout.Evidence().job(root / 'benchmarks/results/training_perf/gpu_queue/jobs/closed')
    assert manifest['label'] == 'closed'
    with pytest.raises(ValueError, match='configured artifact queue'):
        readout.Evidence().job(artifacts / 'unrelated')


def retained(tmp_path, monkeypatch, version=2):
    group_size = {2: 5, 3: 2}[version]
    records_per_update = 2 + 3 * ((35 + group_size - 1) // group_size)
    root = tmp_path / 'root'
    root.mkdir()
    monkeypatch.setattr(readout, 'ROOT', root)
    # Real archived stdlib readers; fixtures never execute GPU/model code.
    sources = {readout.RESEARCH / name: (REAL_ROOT / readout.RESEARCH / name).read_bytes() for name in
               ('baseline32k-inference600-observer-v1.py', 'sft_mfu_20261013/energy_windows.py')}
    fixture = readout.RESEARCH / 'e2b-sft-32k-context-resume-20261011-long-e2b-v1.json'
    sources[fixture] = b'sealed test training fixture'
    monkeypatch.setattr(readout, 'INPUT_SHA', hashlib.sha256(sources[fixture]).hexdigest())
    hybrid2 = readout.RESEARCH / 'sft_mfu_20261013/hybrid_attention_v2.py'
    cache_source = readout.RESEARCH / 'sft_mfu_20261013/attention_cache.py'
    sources.update({hybrid2: b'closed hybrid2 source', cache_source: b'closed SAC16 source'})
    monkeypatch.setattr(readout, 'HYBRID_V2_SHA', hashlib.sha256(sources[hybrid2]).hexdigest())
    monkeypatch.setattr(readout, 'CACHE_SHA', hashlib.sha256(sources[cache_source]).hexdigest())
    run = tmp_path / 'nvme' / 'completed600'
    command = ['python', 'sustained.py', '--output', str(run), '--candidate', 'hybrid', '--attention-cache', '--fine-observer']
    job = make_job(root, 'sustained', sources, command, list(range(6)))
    manifest = json.loads((job / 'job.json').read_text())
    reader = readout.archived(job, manifest, readout.RESEARCH / 'baseline32k-inference600-observer-v1.py')
    start, utc = 1_000_000_000, 1_000_000_000
    minute = reader.MinuteFlops(t0=1., t0_UTC='1970-01-01T00:00:01+00:00', geometries={}, active_gpus=list(range(6)))
    native = dict(workload='SFT', model='e2b', precision='BF16', world_size=6, lora_rank=32, lora_alpha=64,
                  uuids=readout.UUIDS, inputs_sha256=readout.INPUT_SHA, trajectory=True, diagnostic_timing=False, per_rank=[])
    for rank in range(6):
        write(run / f'rank{rank}.runner.json', dict(rank=rank, candidate='hybrid', attention_cache=True,
            fine_observer=True, screen_updates=None, source_sha256=manifest['source_sha256']))
        write(run / f'rank{rank}.runner-complete.json', dict(rank=rank, candidate='hybrid', attention_cache=dict(
            selected_layer_indices=readout.CACHE_LAYERS, max_output_bytes=2300 * 2**20,
            cached_output_bytes=0, peak_cached_output_bytes=100, saved_output_bytes_total=1800,
            cached_forward_calls=16 * 18, reused_forward_calls=16 * 18,
            layers={str(index): dict(cached_forward_calls=18, reused_forward_calls=18) for index in readout.CACHE_LAYERS})))
        rows = [dict(optimizer_step=update, input_tokens=readout.TOKENS[rank], adapter_grad_norm=1.,
                     global_loss_contribution=1.) for update in range(18)]
        native['per_rank'].append(dict(rank=rank, rows=rows, arithmetic=dict(useful_model_training_flops_estimate=23 * 10**13)))
        events = []
        for update in range(1, 18):
            for index in range(records_per_update):
                ordinal = (update - 1) * records_per_update + index + 1
                begin = start + (update - 1) * 35_000_000_000 + index * 50_000_000
                flops, remainder = divmod(23 * 10**13, records_per_update)
                row = dict(record_id=f'{rank}:{start}:{ordinal}', update=update, gpu=rank, useful_flops=flops + (index < remainder),
                           completed=True, stream_join_verified=True, time_bounds_verified=True,
                           start_ns_min=begin, start_ns_max=begin + 1, end_ns_min=begin + 40_000_000,
                           end_ns_max=begin + 40_000_001, event_handles=[ordinal * 2, ordinal * 2 + 1])
                events.append(row)
                minute.add_work(dict(row, host_begin=row['start_ns_min'] / 1e9,
                                     host_completed=row['end_ns_max'] / 1e9), useful_flops=row['useful_flops'])
        write(run / f'rank{rank}.observer.json', dict(rank=rank, gpu_UUIDs=readout.UUIDS, native_measured_updates=17,
            capture_complete=True, actual_event_completion_bounds=True, query_thread_stopped=True,
            capture_disabled=False, run_failed=False, fine_observer=True, observed_end_ns=start + 600_000_000_000,
            fine_observer_version=version, grouped_scope_size=group_size,
            retained_event_count=2 * records_per_update * 17, records=events,
            per_update_useful_conservation=[dict(update=i, records_expected=records_per_update) for i in range(1, 18)],
            ingress=dict(start_ns=start, utc_ns=utc, token='actual', before_ns=start, after_ns=start + 1)))
    write(run / 'result.json', native)
    write(run / 'pm_sync/config.json', dict(token='actual'))
    write(run / 'pm_sync/release.json', dict(token='actual', status='ready'))
    counters = []
    for rank in range(6):
        path = run / 'pm' / f'gpu{rank}' / 'capture.jsonl'
        path.parent.mkdir(parents=True)
        path.write_text('closed raw ledger')
        windows = []
        for index in [*range(10), None]:
            seconds = 600 if index is None else 60
            lo, hi = [seconds * 1e9, 0, 0], [seconds * 2e9, seconds * 1e8, seconds * 1e8]
            windows.append(dict(index=index, seconds=seconds, full_window_counter_coverage=True,
                DRAM_PCIe_read_write_bytes_lower=lo, DRAM_PCIe_read_write_bytes_upper=hi,
                DRAM_PCIe_read_write_GB_s_lower=[value / (seconds * 1e9) for value in lo],
                DRAM_PCIe_read_write_GB_s_upper=[value / (seconds * 1e9) for value in hi]))
        counters.append(dict(gpu=rank, UUID=readout.UUIDS[rank], integrity_passed=True,
                             capture_sha256=readout.sha(path), windows=windows))
    energy_path = run / 'board-energy.jsonl'
    with energy_path.open('w') as stream:
        for second in range(603):
            for uuid in readout.UUIDS:
                stream.write(json.dumps(dict(uuid=uuid, before_ns=second * 10**9, after_ns=second * 10**9 + 1,
                                             millijoules=second * 1000000, error=None)) + '\n')
    energy_reader = readout.archived(job, manifest, readout.RESEARCH / 'sft_mfu_20261013/energy_windows.py')
    work = minute.finish(observed_end=601., capture_complete=True, threshold_pct=10)
    performance = all(row['MFU_lower_pct'] > 10 for row in [work['whole']['full_six_hardware'],
                      *[window['full_six_hardware'] for window in work['windows']]])
    write(run / 'measurement.json', dict(common600=dict(start_ns=start, end_ns=start + 600_000_000_000,
        ingress_waits_included=True), useful_FLOPs=work, counters=counters,
        energy=energy_reader.readout(energy_path, readout.UUIDS, start), complete_measurement=True,
        all_windows_over_10_pct=performance))
    write(run / 'sustained-receipt.json', dict(passed=True, complete_measurement=True, screen_updates=None,
        trainer_exit_code=0, collector_exit_codes={str(rank): 0 for rank in range(6)}, all_windows_over_10_pct=performance))
    hybrid = readout.RESEARCH / 'sft_mfu_20261013/hybrid_attention.py'
    operation_job = make_job(root, 'operation', {hybrid: b'closed source'},
        ['python', '--output', str(root / 'jobs/operation/worker')], [2])
    monkeypatch.setattr(readout, 'HYBRID_V1_SHA', hashlib.sha256(b'closed source').hexdigest())
    operation = operation_job / 'worker' / 'result.json'
    write(operation, dict(schema='sft_mfu_20261013_early_attention_probe_v1', hybrid_source=str(root / hybrid),
        hybrid_source_sha256=readout.sha(operation_job / 'sources' / next(iter(json.loads((operation_job / 'job.json').read_text())['source_sha256'].values()))),
        native_vs_captured_output=dict(finite=True, passed=True), per_family_pass=dict(native_forward_window_backward=True),
        comparisons={family: {name: dict(finite=True, passed=True) for name in ('Y', 'dQ', 'dK', 'dV')} for family in
                     ('native_vs_FP32', 'native_forward_window_backward_vs_FP32', 'native_forward_window_backward_vs_native')}))
    native_state = root / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT600-original-query600-v2/worker/rank2.training-state.safetensors'
    candidate_state = run / 'update17/rank2.training-state.safetensors'
    for state in (native_state, candidate_state):
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_bytes(b'bounded represented checkpoint')
        write(state.with_suffix('.json'), dict(world_size=6))
    monkeypatch.setattr(readout, 'NATIVE17_SHA', readout.sha(native_state))
    quality_sources = {native_state.relative_to(root): native_state.read_bytes(),
        readout.RESEARCH / 'sft_mfu_20261013/quality_score.py': b'closed quality scoring source',
        readout.RESEARCH / 'sft_quality_nll_v1.py': b'closed common native scoring source',
        readout.RESEARCH / 'sft-quality-preparation-v1/sft_quality_holdout44_v1.json': b'sealed test heldout fixture'}
    monkeypatch.setattr(readout, 'HOLDOUT_SHA', hashlib.sha256(
        quality_sources[readout.RESEARCH / 'sft-quality-preparation-v1/sft_quality_holdout44_v1.json']).hexdigest())
    quality_job = make_job(root, 'quality', quality_sources,
        ['python', '--output', str(root / 'jobs/quality/worker'), '--state', 'native=' + str(native_state),
         '--state', 'candidate=' + str(candidate_state)], [3])
    quality = quality_job / 'worker' / 'quality.json'
    def score(state, nll):
        return dict(score=dict(nll=nll), provenance=dict(state=str(state), state_sha256=readout.sha(state),
            metadata_sha256=readout.sha(state.with_suffix('.json')), optimizer_step=17))
    write(quality, dict(schema='sft_mfu_20261013_common_native_quality_v1', fixture_sha256=readout.HOLDOUT_SHA,
        source_sha256=hashlib.sha256(quality_sources[readout.RESEARCH / 'sft_mfu_20261013/quality_score.py']).hexdigest(),
        scorer_sha256=hashlib.sha256(quality_sources[readout.RESEARCH / 'sft_quality_nll_v1.py']).hexdigest(),
        protected129task_evaluation_used=False, training_timing_includes_this_evaluation=False,
        scores=dict(candidate=score(candidate_state, 2.001), native=score(native_state, 2.)), quality_scope='External NLL pilot only',
        paired_repository_uncertainty=dict(candidate_label='candidate', native_label='native',
            upper95_nats_per_token=.005, margin_nats_per_token=.01, observed_NLL_delta=.001, pilot_noninferiority_pass=True)))
    write(run / 'update17/snapshot.json', dict(rank=2, optimizer_step=17, inside_measured_optimizer_interval=True,
                                              files_sha256={candidate_state.name: readout.sha(candidate_state)}))
    return dict(run=run, job=job, operation=operation, quality=quality, quality_job=quality_job)


def mutate(path, function):
    value = json.loads(path.read_text())
    function(value)
    write(path, value)


@pytest.mark.parametrize('version', [2, 3])
def test_exact_legacy_bounds_and_actual_witnesses_without_energy_midpoint(tmp_path, monkeypatch, version):
    args = retained(tmp_path, monkeypatch, version)
    value = readout.publish(readout.ROOT / 'published.json', **args)
    assert value['common600']['observed_end_ns'] == 601_000_000_000
    assert value['common600']['actual_all6_ingress']
    assert value['useful_FLOPs']['whole'] == value['original_measurement']['useful_FLOPs']['whole']['full_six_hardware']
    whole = next(row for row in value['energy']['windows'] if row['index'] is None)
    assert whole['joules_lower'] < whole['joules_upper']
    assert 'joules' not in whole and 'average_power_watts' not in value
    assert value['operation_numerical_qualified'] and value['matched_update17_heldout_pilot_pass']
    assert not value['training_quality_qualified'] and not value['convergence_qualified']
    before = (readout.ROOT / 'published.json').read_bytes()
    with pytest.raises(FileExistsError):
        readout.publish(readout.ROOT / 'published.json', **args)
    assert (readout.ROOT / 'published.json').read_bytes() == before


@pytest.mark.parametrize('failure', ['queue', 'screen', 'clock', 'missing_rank', 'conservation', 'event_reuse',
                                    'mfu', 'counter_hash', 'counter_coverage', 'energy', 'step', 'quality_state', 'archive',
                                    'late_end', 'wrong_uuid', 'nonfinite', 'energy_reset', 'operation_queue', 'grouping'])
def test_incomplete_or_inconsistent_evidence_cannot_publish(tmp_path, monkeypatch, failure):
    args = retained(tmp_path, monkeypatch)
    run, job = args['run'], args['job']
    if failure == 'queue':
        mutate(job / 'receipt.json', lambda value: value.update(exit_code=1))
    elif failure == 'screen':
        mutate(run / 'sustained-receipt.json', lambda value: value.update(screen_updates=2))
    elif failure == 'clock':
        mutate(run / 'rank2.observer.json', lambda value: value['ingress'].update(start_ns=2))
    elif failure == 'missing_rank':
        (run / 'rank2.observer.json').unlink()
    elif failure == 'conservation':
        mutate(run / 'rank2.observer.json', lambda value: value['records'][0].update(useful_flops=1))
    elif failure == 'event_reuse':
        mutate(run / 'rank2.observer.json', lambda value: value['records'][1].update(event_handles=value['records'][0]['event_handles']))
    elif failure == 'grouping':
        mutate(run / 'rank2.observer.json', lambda value: value.update(grouped_scope_size=2, fine_observer_version=3))
    elif failure == 'mfu':
        mutate(run / 'measurement.json', lambda value: value['useful_FLOPs']['windows'][0]['full_six_hardware'].update(MFU_lower_pct=99))
    elif failure == 'counter_hash':
        (run / 'pm/gpu2/capture.jsonl').write_text('changed')
    elif failure == 'counter_coverage':
        mutate(run / 'measurement.json', lambda value: value['counters'][2]['windows'][0].update(full_window_counter_coverage=False))
    elif failure == 'energy':
        mutate(run / 'measurement.json', lambda value: value['energy']['windows'][0].update(joules_lower=1))
    elif failure == 'step':
        mutate(args['quality'], lambda value: value['scores']['candidate']['provenance'].update(optimizer_step=3))
    elif failure == 'quality_state':
        (run / 'update17/rank2.training-state.safetensors').write_bytes(b'changed')
    elif failure == 'archive':
        archive = next(path for path in (job / 'sources').iterdir() if path.is_file())
        archive.write_bytes(b'changed archived source')
    elif failure == 'late_end':
        mutate(run / 'rank2.observer.json', lambda value: value.update(observed_end_ns=600_999_999_999))
    elif failure == 'wrong_uuid':
        mutate(run / 'rank2.observer.json', lambda value: value.update(gpu_UUIDs=list(reversed(value['gpu_UUIDs']))))
    elif failure == 'nonfinite':
        mutate(run / 'result.json', lambda value: value['per_rank'][0]['rows'][1].update(adapter_grad_norm=float('nan')))
    elif failure == 'energy_reset':
        path = run / 'board-energy.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[12]['millijoules'] = 0
        path.write_text('\n'.join(json.dumps(row) for row in rows))
    else:
        mutate(args['operation'].parent.parent / 'receipt.json', lambda value: value.update(exit_code=1))
    destination = readout.ROOT / 'published.json'
    with pytest.raises((ValueError, FileNotFoundError)):
        readout.publish(destination, **args)
    assert not destination.exists()


def test_failed_pilot_is_recorded_separately_from_complete_measurement(tmp_path, monkeypatch):
    args = retained(tmp_path, monkeypatch)
    mutate(args['quality'], lambda value: value['paired_repository_uncertainty'].update(
        upper95_nats_per_token=.02, pilot_noninferiority_pass=False))
    value = readout.build(**args)
    assert value['observer_capture_complete'] and not value['matched_update17_heldout_pilot_pass']
    assert not value['training_quality_qualified']


@pytest.mark.parametrize('failure', ['trained_source', 'worker_source', 'cache_selection', 'cache_replay', 'cache_peak'])
def test_operation_screen_cannot_qualify_other_training_implementation(tmp_path, monkeypatch, failure):
    args = retained(tmp_path, monkeypatch)
    run, job = args['run'], args['job']
    source_name = str(readout.ROOT / readout.RESEARCH / 'sft_mfu_20261013/hybrid_attention_v2.py')
    if failure == 'trained_source':
        # A coherent queue/archive for another implementation must still fail
        # the explicit qualification join, rather than merely a broken hash.
        payload = b'another validly archived implementation'
        digest = hashlib.sha256(payload).hexdigest()
        (job / 'sources' / digest).write_bytes(payload)
        mutate(job / 'job.json', lambda value: value['source_sha256'].update({source_name: digest}))
        pins = json.loads((job / 'job.json').read_text())['source_sha256']
        mutate(job / 'launch.json', lambda value: value.update(source_sha256=pins, job_sha256=readout.sha(job / 'job.json')))
    elif failure == 'worker_source':
        mutate(run / 'rank2.runner.json', lambda value: value['source_sha256'].update({source_name: '0' * 64}))
    elif failure == 'cache_selection':
        mutate(run / 'rank2.runner-complete.json', lambda value: value['attention_cache'].update(selected_layer_indices=readout.CACHE_LAYERS[:-1]))
    elif failure == 'cache_replay':
        mutate(run / 'rank2.runner-complete.json', lambda value: value['attention_cache'].update(reused_forward_calls=287))
    else:
        mutate(run / 'rank2.runner-complete.json', lambda value: value['attention_cache'].update(peak_cached_output_bytes=2300 * 2**20 + 1))
    destination = readout.ROOT / 'published.json'
    with pytest.raises(ValueError):
        readout.publish(destination, **args)
    assert not destination.exists()
