"""Default-off closed pilot joins; consume controller diagnostics, never state payloads."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys

controller = __import__('baseline32k-large-SFT-fusedKV-pilot-controller-v1')
large = __import__('baseline32k-large-SFT600-observer-query600-readout-v1')
worker = controller.worker
read, sha, require = large.read, large.sha, large.require


def counter_interval(directory, gpu, UUID, start, stop):
    # Exact original five-column, final-drain, all-anchor and containment body.
    source = inspect.getsource(large.counter_windows)
    changes = [('for index in range(11):', 'for index in (10,):'),
               ('start+600_000_000_000', 'interval_stop_ns')]
    original = source
    for before, after in changes:
        require(source.count(before) == 1, 'One original counter interval seam')
        source = source.replace(before, after)
    inverse = source
    for before, after in reversed(changes):
        inverse = inverse.replace(after, before)
    require(inverse == original and type(start) is type(stop) is int and stop > start,
            'Complete source inverse and actual bounded native interval')
    namespace = dict(large.counter_windows.__globals__, interval_stop_ns=stop)
    exec(compile(source, str(Path(large.__file__).resolve()), 'exec'), namespace)
    return namespace['counter_windows'](directory, gpu, UUID, start)


def analyze(job):
    job = Path(job).resolve(); output = job/'worker'; evidence = {}
    def metadata(path, cap=4*2**20):
        value = read(path, cap); evidence[str(path)] = sha(path); return value
    manifest, launch, receipt = [metadata(job/name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(receipt.get('exit_code') is not None and receipt.get('finished_utc'), 'Closed receipt; no polling')
    require(manifest['label'] == 'baseline32k-large-SFT-fusedKV-pilot-v1'
            and manifest['gpus'] == launch['gpus'] == list(range(6))
            and manifest['source_sha256'] == launch['source_sha256']
            and launch['job_sha256'] == sha(job/'job.json'), 'Actual all6 launch/source identity')
    for name, digest in manifest['source_sha256'].items():
        path = job/'sources'/digest
        require(path.stat().st_size <= 8*2**20 and sha(path) == digest, 'Bounded source archive: '+name)
    AP_digest = manifest['source_sha256'][str(worker.AP)]
    prep = metadata(job/'sources'/manifest['source_sha256'][str(worker.PREP)])
    plan = metadata(job/'sources'/AP_digest)
    worker.validate_plan(prep, plan)
    require(plan['pilot'] == worker.PILOT and plan['comparison_policy'] == controller.POLICY
            and plan['root_admission']['admitted']
            and all(manifest['source_sha256'].get(p) == d for p, d in plan['source_sha256'].items()),
            'Actual protected original recipe/policy/admitted sources')
    reference = plan['root_admission']['review']
    require(manifest['source_sha256'][reference['path']] == reference['sha256'], 'Root review archive join')
    review = metadata(job/'sources'/reference['sha256'])
    require(review['source_review_passed'] and review['root_authorized_once']
            and all(manifest['source_sha256'].get(p) == d for p, d in review['additional_source_sha256'].items()),
            'Actual original Python endpoint closure retained')
    summary = metadata(output/'summary.json') if (output/'summary.json').is_file() else {}
    report = dict(schema='baseline32k_large_SFT_fusedKV_pilot_closed_readout_v1', closed=True,
        checked_at_UTC=datetime.now(timezone.utc).isoformat(), label=job.name,
        queue_exit_code=receipt['exit_code'], queue_reason=receipt.get('reason'),
        finished_UTC=receipt['finished_utc'], wall_seconds=receipt.get('wall_seconds'),
        source_pin_count=len(manifest['source_sha256']), source_archive_join=True,
        reader_source_sha256=sha(Path(__file__).resolve()),
        controller={key: summary.get(key) for key in ('passed', 'error', 'reason', 'trainer_exit_code',
                    'collector_exit_codes', 'seconds', 'peak_aggregate_trainer_rss_bytes')},
        native_runtime_complete=False, firststep_diagnostic_join_complete=False,
        firststep_diagnostic_passed=None, ranks=[], counters=[], counter_errors=[], failures=[])
    if receipt['exit_code'] != 0:
        report['failures'].append(dict(scope='queue', error='Nonzero exit; reason='+str(receipt.get('reason'))))
    if summary.get('error'): report['failures'].append(dict(scope='controller', error=summary['error']))
    for rank in range(6):
        for path in sorted(output.glob(f'rank{rank}*failure.json')):
            value = metadata(path); report['failures'].append(dict(scope='rank'+str(rank), path=str(path),
                type=value.get('type'), error=value.get('message') or value.get('error')))
    try:
        require(metadata(output/'launch.json')['plan_sha256'] == AP_digest, 'Actual worker admission join')
        results = [metadata(output/f'rank{rank}.json') for rank in range(6)]
        native = [metadata(output/f'rank{rank}.result.json') for rank in range(6)]
        observer = [metadata(output/f'rank{rank}.SFT600-observer.json') for rank in range(6)]
        controller.old.validate_observer_outputs(output, results, plan)  # Scalar only, original actual guard.
        initial = plan['baseline']['initial_adapter_sha256']
        require(all(row['original_adapter_sha256'] == initial for row in native)
                and len({row['postupdate_adapter_sha256'] for row in native}) == 1,
                'Same represented initial adapters and original all6 candidate replica agreement')
        report['native_runtime_complete'] = True
        for rank in range(6):
            rows = results[rank]['rows']; value = native[rank]; side = observer[rank]
            report['ranks'].append(dict(rank=rank, UUID=plan['GPU_UUIDs'][rank],
                raw_gathers=value['raw_gathers'], all220_gradients=value['all220_LoRA_gradients'],
                optimizer_steps=value['optimizer_steps'], cleanup_complete=value['cleanup_complete'],
                represented_initial_adapter_sha256=value['original_adapter_sha256'],
                candidate_postupdate_adapter_sha256=value['postupdate_adapter_sha256'],
                ingress=side['ingress'], phase_record_counts=dict(Counter(row['phase'] for row in side['records'])),
                capture_complete=side['capture_complete'], capture_disabled=side['capture_disabled'],
                warmup=rows[0], measured=rows[1], original_useful_arithmetic=value['arithmetic'],
                peak_allocated_bytes=max(row['peak_allocated_bytes'] for row in value['phases']),
                peak_reserved_bytes=max(row['peak_reserved_bytes'] for row in value['phases'])))
        start = observer[0]['ingress']['common_start_ns']
        # Original joined-end energy snapshots, rounded down by one ns. No clock fit.
        stop = min(math.floor(row['rows'][1]['stop_monotonic_seconds']*1e9)-1 for row in results)
        report['common_measured_interval'] = dict(start_ns=start, stop_ns=stop, seconds=(stop-start)/1e9,
            scope='Actual rank0 post-warmup ingress through earliest original measured joined-end snapshot; host waits included. One update, not600qualification.')
        for rank in range(6):
            try: report['counters'].append(counter_interval(output/'pm'/f'gpu{rank}', rank, plan['GPU_UUIDs'][rank], start, stop))
            except (ValueError, OSError, KeyError, StopIteration, AssertionError, MemoryError) as error:
                report['counter_errors'].append(dict(gpu=rank, error=str(error) or type(error).__name__, DRAM=None, PCIe=None))
        report['original_native_loop_energy'] = metadata(output/'result.json').get('measured_loop')
        report['loss_gradient_diagnostics'] = dict(
            global_warmup_loss=math.fsum(row['rows'][0]['global_loss_contribution'] for row in results),
            global_measured_loss=math.fsum(row['rows'][1]['global_loss_contribution'] for row in results),
            scope='Original warmup reset/one measured loss and reduced preclip norm; no raw-gradient oracle.')
    except (ValueError, OSError, KeyError, TypeError, AssertionError) as error:
        report['failures'].append(dict(scope='native_observer_join', error=str(error) or type(error).__name__))
    try:
        pilot = metadata(output/'fusedKV-pilot.json')
        require(pilot['policy'] == controller.POLICY and len(pilot['per_rank']) == len(pilot['ledgers']) == 6,
                'Controller-written first-step scalar diagnostic contract')
        baseline = plan['baseline']; reference_metadata = metadata(job/'sources'/baseline['metadata_sha256'])
        for rank, row in enumerate(pilot['per_rank']):
            require(row['rank'] == rank and set(row['components']) == {'parameter', 'exp_avg', 'exp_avg_sq'}
                    and all(c['tensors'] == 220 and 0 <= c['passed'] <= 220 and len(c['worst8']) <= 8
                            for c in row['components'].values()), 'All220 diagnostics per original component')
            ledger = metadata(output/f'rank{rank}.fusedKV-ledger.json')
            require(ledger == pilot['ledgers'][rank] and ledger['contract'] == worker.PILOT
                    and ledger['passed'] and ledger['kv_fusion_ledger'] == worker.expected(plan['operation']['actual_tokens'][rank]),
                    'Actual exact two-pass global fusion ledger join')
            geometry = metadata(output/f'rank{rank}.training-state.json')
            require(geometry == dict(reference_metadata, rank=rank), 'Original all880 state-key geometry metadata')
            state = output/f'rank{rank}.training-state.safetensors'
            require(state.stat().st_size == baseline['state_stat'][2], 'Original bounded exported-state byte count')
            row['state_artifact'] = dict(path=str(state), stat=controller.stat(state),
                payload_read_by_reader=False, payload_sha256=None, metadata_sha256=sha(output/f'rank{rank}.training-state.json'))
        declared = all(row['passed'] for row in pilot['per_rank'])
        require(pilot['passed'] == declared and (not summary.get('passed') or summary.get('pilot') == metadata(output/'fusedKV-pilot.json')),
                'Original diagnostic decision and controller publication join')
        report.update(firststep_diagnostic_join_complete=True, firststep_diagnostic_passed=declared,
            controller_written_firststep_diagnostics=pilot,
            scalar_diagnostics_scope='Controller already read actual CPU states after counters stopped. Reader checks metadata/artifact/report joins; it does not repeat numerical reductions or binary payload hashing.')
        if not declared: report['failures'].append(dict(scope='firststep_diagnostics', error='Predeclared state/loss/norm diagnostic bounds failed'))
    except (ValueError, OSError, KeyError, TypeError, AssertionError) as error:
        report['failures'].append(dict(scope='firststep_diagnostic_join', error=str(error) or type(error).__name__))
    report.update(first_failure=report['failures'][0] if report['failures'] else None,
        failure_order='Reader scope order, not chronology.', counter_capture_all6_integrity_passed=len(report['counters']) == 6,
        counter_common_interval_all6_coverage=len(report['counters']) == 6 and all(
            row['windows'][0]['full_window_counter_coverage'] for row in report['counters']),
        common_interval_energy_joules=None, minutely_average_board_watts=None, MFU=None,
        energy_scope='Original perrank energy snapshots have different endpoints; exact common/minute power remains unknown.',
        numerical_qualified=False, training_quality_qualified=False, performance_gain_qualified=False,
        overhead_qualified=False, ten_minute_target_qualified=False, evidence_sha256=evidence)
    require(not any(name in sys.modules for name in ('torch', 'transformers', 'triton', 'numpy', 'pynvml')),
            'Offline scalar reader; no framework/hardware API')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.closed is None: print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"AP_or_dispatch":false}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43}, 'CPU43 offline reader only')
        resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); signal.alarm(60)
        value = analyze(args.closed)
        if args.output:
            with args.output.open('x') as file: json.dump(value, file, indent=2, allow_nan=False); file.write('\n')
        print(json.dumps({key: value[key] for key in ('queue_exit_code', 'native_runtime_complete',
            'firststep_diagnostic_join_complete', 'firststep_diagnostic_passed', 'first_failure', 'counter_errors')}))
