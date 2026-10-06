"""Summarize saved continuation snapshots without claiming campaign duty or energy."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_suffix('.json')
GROUPS = {'5090': [0, 1, 5], '4090': [2, 3, 4]}


def groups(values):
    return {name: {'GPU_indices': indices,
                   'arithmetic_mean_GPU_utilization_percent': statistics.fmean(
                       value for index in indices for value in values[index])}
            for name, indices in GROUPS.items()}


def readout():
    recordings, pins = {}, {}
    for version in (4, 5, 6):
        path = ROOT / f'workstation_campaign/parallel_continuation_after_engineering27_RAM_GPU_v{version}.jsonl'
        raw = path.read_bytes()
        assert raw and raw.endswith(b'\n')
        rows = [json.loads(line) for line in raw.splitlines()]
        values = {index: [] for index in range(7)}
        parallel_values = {index: [] for index in range(7)}
        parallel_count = 0
        for row in rows:
            current = {}
            for cells in csv.reader(io.StringIO(row['gpu_csv'])):
                index = int(cells[0])
                assert index not in current and cells[2].strip().endswith('%')
                current[index] = float(cells[2].strip().removesuffix('%'))
                assert 0 <= current[index] <= 100
            assert set(current) == set(values)
            for index, value in current.items():
                values[index].append(value)
            units = {unit['id']: (unit.get('properties') or {}).get('ActiveState') for unit in row['units']}
            panel_id = 'CONTROLLEDRESUM4090PANEL2' if version == 4 else 'CONTROLLEDRESUM4090PANEL3'
            if all(units.get(ident) == 'active' for ident in (
                    'LONG32KSUMMARYACTOR2', 'LONG32KTRAINK6COLLECT1',
                    'CONTROLLEDRESUM4090ACTOR1', panel_id)):
                parallel_count += 1
                for index, value in current.items():
                    parallel_values[index].append(value)
        recordings[path.name] = {
            'first_utc': rows[0]['utc'], 'last_utc': rows[-1]['utc'], 'sample_count': len(rows),
            'per_group': groups(values),
            'per_GPU': {str(index): {'sample_count': len(vals),
                'arithmetic_mean_GPU_utilization_percent': statistics.fmean(vals),
                'minimum_snapshot_percent': min(vals), 'maximum_snapshot_percent': max(vals)}
                for index, vals in values.items()},
            'both_actor_and_collector_groups_observed_active': {
                'sample_count': parallel_count,
                'per_group': groups(parallel_values) if parallel_count else None,
                'qualification': 'All four exact-owner observers recorded active; service activity is not proof of continuous compute.'}}
        pins[str(path.relative_to(ROOT))] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    return {'kind': 'final_parallel_GPU_snapshot_CPU_readout_v1', 'status': 'final_saved_snapshot_readout',
            'utc': datetime.now(timezone.utc).isoformat(), 'CPU_only': True,
            'whole_campaign_duty_cycle_measured': False, 'whole_campaign_energy_or_money_measured': False,
            'per_recording': recordings, 'source_sha256': pins,
            'interpretation': ['Arithmetic means describe utilization at saved, roughly30-second sample timestamps only.',
                'Recordings cover portions of the final continuation, overlap in time and are reported separately.',
                'The final recording includes intentionally released5090 resources after their fixed jobs completed.',
                'Do not infer whole-campaign utilization, exact duty, energy, money or causal throughput from these samples.',
                'GPU6 is unrelated and excluded from group means; its point samples are retained only for inventory.'],
            'reader_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args()
    report = readout()
    if args.write_report:
        with OUT.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
    print(json.dumps({'status': report['status'], 'per_recording': {
        name: {key: row[key] for key in ('first_utc', 'last_utc', 'sample_count', 'per_group')}
        for name, row in report['per_recording'].items()}}))


if __name__ == '__main__':
    main()
