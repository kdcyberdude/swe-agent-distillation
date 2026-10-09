"""CPU-only readout of terminal PM v3 timestamp reproduction; no rate promotion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    began = time.monotonic()
    job = json.loads((args.job / 'job.json').read_text())
    parent = json.loads((args.job / 'receipt.json').read_text())
    receipt = json.loads((args.job / 'worker/pilot-receipt.json').read_text())
    assert parent['gpus'] == [2] and receipt['physical_gpu'] == 2
    evidence = [args.job / name for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
    evidence += list((args.job / 'worker').glob('*'))
    evidence = [p for p in evidence if p.is_file()]
    for original, digest in job['source_sha256'].items():
        archived = args.job / 'sources' / digest
        assert sha(archived) == digest, original
        evidence.append(archived)
    records = [json.loads(line) for line in (args.job / 'worker/capture.jsonl').read_text().splitlines()]
    diagnostics = [r for r in records if r['type'] == 'sample_before_validation']
    samples = [r for r in records if r['type'] == 'sample']
    boundaries = [r for r in records if r['type'] == 'previous_boundary_requery']
    emitted = {r['index']: r for r in samples}
    assert list(emitted) == list(range(len(samples)))
    assert [r['index'] for r in diagnostics] == list(range(len(diagnostics)))
    invalid, stored_invalid, differences = [], [], []
    for row in diagnostics:
        assert row['nonpositive'] == (row['end_cpu_ns'] <= row['start_cpu_ns'])
        assert row['overlap_with_original_previous'] == bool(row['previous_accepted_end_cpu_ns'] and row['start_cpu_ns'] < row['previous_accepted_end_cpu_ns'])
        assert row['uint64_max'] == (2**64 - 1 in (row['start_cpu_ns'], row['end_cpu_ns']))
        assert row['stored_timestamp_return_code'] == 0
        if row['index']:
            previous = diagnostics[row['index'] - 1]
            if row['stored_end_ns'] <= row['stored_start_ns'] or row['stored_start_ns'] < previous['stored_end_ns']:
                stored_invalid.append(row['index'])
        if row['nonpositive'] or row['overlap_with_original_previous'] or row['uint64_max']:
            invalid.append(row)
        if row['index'] in emitted:
            old = emitted[row['index']]
            assert (row['start_cpu_ns'], row['end_cpu_ns'], row['metric_values_bytes']) == (old['start_cpu_ns'], old['end_cpu_ns'], old['metric_values_bytes'])
    for boundary in boundaries:
        assert boundary['return_code'] == 0
        old = emitted[boundary['index']]
        assert boundary['original_accepted_end_cpu_ns'] == old['end_cpu_ns']
        change = boundary['current_converted_end_cpu_ns'] - old['end_cpu_ns']
        if change:
            differences.append({**boundary, 'requeried_minus_original_end_ns': change})
    if invalid:
        assert parent['exit_code'] != 0 and len(invalid) == 1 and len(diagnostics) == len(samples) + 1
        failure = invalid[0]
        boundary = next(r for r in boundaries if r['decode_batch'] == failure['decode_batch'])
        facts = {'failed_row': failure, 'previous_boundary_requery': boundary,
                 'overlap_with_original_end_ns': failure['previous_accepted_end_cpu_ns'] - failure['start_cpu_ns'],
                 'gap_to_requeried_previous_end_ns': failure['start_cpu_ns'] - boundary['current_converted_end_cpu_ns'],
                 'previous_endpoint_conversion_changed': boundary['current_converted_end_cpu_ns'] != boundary['original_accepted_end_cpu_ns'],
                 'previous_stored_end_ns': diagnostics[failure['index'] - 1]['stored_end_ns'],
                 'stored_gap_to_previous_end_ns': failure['stored_start_ns'] - diagnostics[failure['index'] - 1]['stored_end_ns']}
    else:
        facts = None
    work = [json.loads(line) for line in (args.job / 'worker/workload.jsonl').read_text().splitlines()]
    report = {'status': 'rejected capture; timestamp conversion movement witnessed' if invalid else 'no timestamp rejection witnessed',
              'scope': 'Synthetic one-projection BF16 GPU2 reproduction only; no SFT, all-GPU, isolated throughput or quality qualification',
              'parent_exit_code': parent['exit_code'], 'parent_wall_seconds': parent['wall_seconds'],
              'controller_status': receipt['status'], 'first_rejected_sample_facts': facts,
              'observed_endpoint_conversion_changes': differences,
              'stored_invalid_observation_indices': stored_invalid,
              'stored_post_guard_durations_ns': sorted({r['stored_end_ns'] - r['stored_start_ns'] for r in diagnostics[1:]}),
              'stored_post_guard_gaps_ns': sorted({r['stored_start_ns'] - diagnostics[i - 1]['stored_end_ns'] for i, r in enumerate(diagnostics) if i}),
              'observed_samples': len(diagnostics), 'accepted_samples_including_discarded_guard': len(samples),
              'nonzero_observed_metric_intervals': sum(any(r['metric_values_bytes']) for r in diagnostics[1:]),
              'all_decode_API_success_no_overflow': all(r['return_code'] == 0 and r['overflow'] == 0 for r in records if r['type'] == 'decode'),
              'clock_observations': [r for r in records if r['type'] == 'clock_anchor'],
              'workload_events': work, 'interpretation': 'Observed re-query changes the previously accepted CPU endpoint. Its new value equals the rejected next start while stored samples remain contiguous. This establishes mixed conversion epochs at this boundary; it does not identify the internal calibration implementation or whether extra diagnostic clock calls contributed.',
              'next_test': 'After Stop+completeDrain, snapshot all timestamps while the object remains live, verify repeat queries remain bit exact, then apply unchanged strict interval/byte gates. Retain all online observations; no overlap tolerance or raw-GPU timestamp substitution.',
              'whole_update_dram_bytes': None, 'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None,
              'evidence_sha256': {str(p.resolve()): sha(p) for p in [*evidence, Path(__file__)]},
              'wall_seconds': time.monotonic() - began, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    assert report['wall_seconds'] < 120 and report['peak_rss_bytes'] < 2 * 1024**3
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('status', 'parent_wall_seconds', 'first_rejected_sample_facts', 'nonzero_observed_metric_intervals', 'wall_seconds', 'peak_rss_bytes')}))


if __name__ == '__main__':
    main()
