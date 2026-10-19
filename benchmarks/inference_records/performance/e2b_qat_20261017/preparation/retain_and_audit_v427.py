"""Join selected V312 work windows to unchanged board and hardware observers."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE.parents[3]
PREP = BASE / 'preparation/window_frontier_v426'
RECORD = BASE / 'runs_mtp4_M32_mem95_state15_v312/20261018T225056Z-34314951'
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_readout_10m import boards, hardware


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    frontier = read(PREP / 'closed_frontier.json')
    assert frontier['passed'] and frontier['full_window_exact_conservation']
    run = Path(frontier['source_run'])
    manifest = read(RECORD / 'hardware_artifact_manifest.json')
    measurement = read(RECORD / 'measurement.json')
    uuids = [measurement['power_energy']['per_gpu'][str(i)]['uuid'] for i in range(6)]
    assert len(set(uuids)) == 6
    sources = [run / 'performance/boards.csv'] + sorted((run / 'performance').glob('*.sqlite'))
    assert sources[1:]
    for path in sources:
        assert path.stat().st_size == manifest[str(path)]['bytes']
        assert sha(path) == manifest[str(path)]['sha256']
    original = read(run / 'performance/window.json')
    assert sha(run / 'performance/window.json') == frontier['source_files'][str(run / 'performance/window.json')]['sha256']
    selected = [
        ('highest_5s_lower_bound', max(frontier['windows']['5']['rows'], key=lambda r: r['lower_pct'])),
        ('highest_10s_lower_bound', max(frontier['windows']['10']['rows'], key=lambda r: r['lower_pct'])),
        ('lowest_10s_lower_bound', min(frontier['windows']['10']['rows'], key=lambda r: r['lower_pct'])),
    ]
    rows = []
    for label, work in selected:
        begin = original['start_monotonic'] + work['start_seconds']
        end = begin + work['seconds']
        power = boards(run / 'performance/boards.csv', begin, end, uuids)
        counters = hardware(run / 'performance', begin, end, uuids)
        covered = power['min_power_coverage'] >= .995 and counters['all_six_DRAM_PCIe_coverage_passed']
        rows.append(dict(label=label, **work, same_window_coverage_passed=covered,
            power_energy=power, hardware=counters,
            total_DRAM_read_GB_s=sum(v['metrics']['DRAM Read Bandwidth [Throughput %]']['mean_GB_s']
                for v in counters['per_gpu'].values()) if covered else None,
            total_DRAM_write_GB_s=sum(v['metrics']['DRAM Write Bandwidth [Throughput %]']['mean_GB_s']
                for v in counters['per_gpu'].values()) if covered else None))
    result = dict(passed=True, source_run=str(run), source_sha256=sha(Path(__file__)),
        frontier_sha256=sha(PREP / 'closed_frontier.json'),
        additional_source_files={str(p): manifest[str(p)] for p in sources}, selected_windows=rows,
        all_selected_windows_coverage_passed=all(r['same_window_coverage_passed'] for r in rows),
        scope='Post-hoc descriptive extrema selected from the retained original V312 bins. '
              'Unchanged observed-interval board-energy/DRAM/PCIe helpers and original>=.995 coverage '
              'policy. No extrapolation of gaps, new inference, causal comparison, hardware ceiling, '
              'task quality or600s qualification. Power excludes the host; PCIe counters retain native units.')
    with (PREP / 'selected_hardware_v427.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps([dict(label=r['label'], lower_pct=r['lower_pct'], upper_pct=r['upper_pct'],
        covered=r['same_window_coverage_passed'], watts=r['power_energy']['sum_mean_board_watts'],
        joules=r['power_energy']['observed_power_integral_joules'], read_GB_s=r['total_DRAM_read_GB_s'],
        write_GB_s=r['total_DRAM_write_GB_s']) for r in rows], indent=2))
    audit = SimpleNamespace(RUN=run, RECORD=RECORD)
