"""Twenty-percent average gate over unchanged useful-work/counter/energy bounds."""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_milestone_readout as milestone
except ImportError:
    import large_sft_milestone_readout as milestone


def measured20(report, uuids):
    covered, error = milestone.average_gate(report, uuids)
    return bool(covered and not error
        and report['sustained_MFU']['whole']['full_six_hardware']['MFU_lower_pct'] > 20), error


def analyze(job):
    reader = milestone.reader
    def read(path):
        return json.loads(Path(path).read_text())
    manifest = read(Path(job) / 'job.json')
    launch = read(Path(job) / 'launch.json')
    plan = read(Path(job) / 'sources' / manifest['source_sha256'][launch['command'][3]])
    record = plan['measurement_policy20']
    paths = [Path(record['path']), Path(__file__), Path(reader.__file__), Path(milestone.__file__)]
    for path in paths:
        digest = manifest['source_sha256'].get(str(path.absolute()))
        reader.require(digest == reader.sha(path)
            and reader.sha(Path(job) / 'sources' / digest) == digest, 'Missing or stale prelaunch20-percent readout pin')
    policy = read(Path(job) / 'sources' / record['sha256'])
    reader.require(record['sha256'] == reader.sha(record['path'])
        and policy['declared_before_sustained_candidate_run']
        and policy['continuous_postwarmup_seconds'] == 600
        and policy['average_useful_MFU_lower_bound_strictly_greater_than_pct'] == 20
        and policy['all_ten_one_minute_windows_reported']
        and policy['individual_minute_target_required'] is False, 'Prospective20-percent measurement policy changed')
    report = reader.analyze(job)
    passed, error = measured20(report, launch['uuids'])
    report.update(sustained_average20_measured=passed, average20_coverage_error=error,
        measurement_policy20=record, optimized_readout_sha256=reader.sha(__file__))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = analyze(args.job)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(dict(sustained_average20_measured=report['sustained_average20_measured'], failures=report['failures']))
    raise SystemExit(0 if report['sustained_average20_measured'] else 1)


if __name__ == '__main__':
    main()
