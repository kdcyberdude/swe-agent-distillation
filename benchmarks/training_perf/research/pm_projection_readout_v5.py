"""CPU-only strict readout of a terminal stopped-image PM v5 reproduction."""
import argparse
import hashlib
import json
import math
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
    evidence += [p for p in (args.job / 'worker').iterdir() if p.is_file()]
    for original, digest in job['source_sha256'].items():
        archived = args.job / 'sources' / digest
        assert sha(archived) == digest, original
        evidence.append(archived)
    records = [json.loads(line) for line in (args.job / 'worker/capture.jsonl').read_text().splitlines()]
    by_type = {}
    for row in records:
        by_type.setdefault(row['type'], []).append(row)
    online = by_type.get('sample_observation', [])
    snapshots = by_type.get('final_timestamp_snapshot', [])
    final = by_type.get('final_sample_before_validation', [])
    samples = by_type.get('sample', [])
    errors = by_type.get('error', [])
    summary = None
    valid = parent['exit_code'] == 0 and receipt['collector_exit_code'] == 0 and receipt['status'] == 'timestamp_component_reproduction_complete'
    if valid:
        assert not errors and not by_type.get('final_timestamp_instability')
        count = len(samples)
        assert count > 1 and len(online) == len(snapshots) == len(final) == count
        for collection in (online, snapshots, final, samples):
            assert [r['index'] for r in collection] == list(range(count))
        config = by_type['config']
        assert len(config) == 1 and config[0]['num_passes'] == 1 and config[0]['chip'] == 'ad102' and config[0]['availability_verified_on_device']
        assert [r['name'] for r in by_type['metric']] == ['dram__bytes_read.sum', 'dram__bytes_write.sum', 'dram__bytes.sum']
        assert all(r['unit'] == 'byte' and r['scope'] == 'device' for r in by_type['metric'])
        assert all(r['return_code'] == 0 and not r['overflow'] and r['stop_reason'] in (0, 2) for r in by_type['decode'])
        assert by_type['decode'][-1]['stop_reason'] == 2
        begin, end = by_type['finalization_begin'], by_type['finalization_end']
        assert len(begin) == len(end) == 1 and begin[0]['sampling_stopped'] and begin[0]['complete_drain']
        assert begin[0]['completed_samples'] == count and begin[0]['further_decode_calls'] == 0
        assert end[0]['counter_image_unchanged'] and end[0]['all_metric_values_match_online'] and end[0]['strict_final_intervals_valid']
        first, last = records.index(begin[0]), records.index(end[0])
        assert not any(r['type'] in ('decode', 'clock_anchor') for r in records[first + 1:last])
        stability = by_type['final_timestamp_stability']
        assert [r['stage'] for r in stability] == ['before_metrics', 'after_metrics']
        assert all(r['samples_requeried'] == count and r['all_bit_exact'] for r in stability)
        assert len(by_type['sampling_disabled']) == 1 and by_type['sampling_disabled'][0]['success']
        previous, covered, gaps = 0, 0, 0
        for index, (o, t, f, s) in enumerate(zip(online, snapshots, final, samples)):
            assert (t['start_cpu_ns'], t['end_cpu_ns']) == (f['start_cpu_ns'], f['end_cpu_ns']) == (s['start_cpu_ns'], s['end_cpu_ns'])
            assert o['metric_values_bytes'] == f['metric_values_bytes'] == s['metric_values_bytes']
            assert f['metric_values_match_online']
            assert f['previous_accepted_end_cpu_ns'] == previous
            start, stop = s['start_cpu_ns'], s['end_cpu_ns']
            assert s['discard_first'] == (index == 0)
            if index:
                assert not f['nonpositive'] and not f['overlap_with_original_previous']
                assert stop > start and (not previous or start >= previous)
                values = s['metric_values_bytes']
                assert len(values) == 3 and all(math.isfinite(v) and v >= 0 for v in values)
                assert math.isclose(values[0] + values[1], values[2], rel_tol=16 * 2**-52, abs_tol=1)
                covered += stop - start
                gaps += start - previous if previous else 0
                previous = stop
            else:
                assert previous == 0  # Entire predeclared guard contributes no endpoint/time/bytes.
        totals = [math.fsum(s['metric_values_bytes'][i] for s in samples[1:]) for i in range(3)]
        old_summary = by_type['summary']
        assert len(old_summary) == 1
        old_summary = old_summary[0]
        assert old_summary['discarded_guard_samples'] == 1
        assert old_summary['accepted_samples'] == count - 1 and old_summary['covered_ns'] == covered and old_summary['gap_ns'] == gaps and old_summary['incomplete_trailing_samples'] == 0
        assert totals == [old_summary['read_bytes'], old_summary['write_bytes'], old_summary['total_bytes']]
        assert math.isclose(old_summary['covered_dram_gb_s'], totals[2] / covered, rel_tol=1e-14)
        assert sha(args.job / 'worker/counter-image-before-final.bin') == sha(args.job / 'worker/counter-image.bin')
        summary = {'device_sampled_read_bytes': totals[0], 'device_sampled_write_bytes': totals[1],
                   'device_sampled_total_bytes': totals[2], 'covered_cpu_time_ns': covered,
                   'gap_ns': gaps, 'accepted_intervals': count - 1,
                   'diagnostic_covered_device_dram_gb_s': totals[2] / covered,
                   'finalization_wall_seconds': (end[0]['monotonic_ns'] - begin[0]['monotonic_ns']) / 1e9}
    raw_gaps = [r['stored_start_ns'] - online[i - 1]['stored_end_ns'] for i, r in enumerate(online) if i]
    report = {'status': 'PASS bounded stopped-image timestamp protocol with whole guard0 discard' if valid else 'rejected reproduction; no valid aggregate',
              'scope': 'One GPU2 synthetic BF16 gate dimensions, no checkpoint/LoRA/NCCL/SFT. Device-wide counters include declared graphics context. This establishes bounded collector behavior only.',
              'parent_exit_code': parent['exit_code'], 'parent_wall_seconds': parent['wall_seconds'],
              'observed_online_timestamp_overlaps': sum(bool(r['overlap_with_original_previous']) for r in online),
              'observed_online_nonpositive_intervals': sum(bool(r['nonpositive']) for r in online),
              'stored_post_guard_durations_ns': sorted({r['stored_end_ns'] - r['stored_start_ns'] for r in online[1:]}),
              'stored_post_guard_gaps_ns': sorted(set(raw_gaps)),
              'final_timestamp_stability_records': by_type.get('final_timestamp_stability', []),
              'final_timestamp_instability_records': by_type.get('final_timestamp_instability', []),
              'errors': errors, 'component_counter_diagnostic': summary,
              'discarded_guard0_evidence': final[0] if final else None,
              'scope_limits': ['Exactly predeclared index0 guard is excluded from all time/bytes/endpoint accounting; no post-guard skip, overlap tolerance or GPU-toCPU timestamp substitution was used.', 'All CPU timestamp re-queries are compared to one stopped-object snapshot; this does not reveal internal calibration mechanics.', 'Synthetic workload timing is diagnostic and excluded from performance frontiers.', 'Passing one bounded capture does not prove long-update phase boundaries or six-GPU collection.'],
              'whole_update_dram_bytes': None, 'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None,
              'evidence_sha256': {str(p.resolve()): sha(p) for p in [*evidence, Path(__file__)]},
              'wall_seconds': time.monotonic() - began, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    assert report['wall_seconds'] < 120 and report['peak_rss_bytes'] < 2 * 1024**3
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('status', 'parent_wall_seconds', 'observed_online_timestamp_overlaps', 'component_counter_diagnostic', 'wall_seconds', 'peak_rss_bytes')}))


if __name__ == '__main__':
    main()
