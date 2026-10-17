"""Strict25-percent average over conserved work,600seconds,counters and energy."""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_group2_readout as group2
    from . import large_sft_milestone_readout as milestone
except ImportError:
    import large_sft_group2_readout as group2
    import large_sft_milestone_readout as milestone


def measured25(report,uuids):
    complete,error=milestone.average_gate(report,uuids)
    return bool(complete and error is None
        and report['sustained_MFU']['whole']['full_six_hardware']['MFU_lower_pct']>25),error


def analyze(job):
    reader=milestone.reader;job=Path(job)
    manifest=json.loads((job/'job.json').read_text());launch=json.loads((job/'launch.json').read_text())
    planpath=manifest['command'][manifest['command'].index('--plan')+1]
    plan=json.loads((job/'sources'/manifest['source_sha256'][planpath]).read_text())
    record=plan['measurement_policy25']
    for path in (Path(record['path']),Path(__file__),Path(group2.__file__),Path(reader.__file__),Path(milestone.__file__)):
        digest=manifest['source_sha256'].get(str(path.absolute()))
        reader.require(digest==reader.sha(path) and reader.sha(job/'sources'/digest)==digest,
                       'Missing/stale prelaunch25-percent measurement pin')
    policy=json.loads((job/'sources'/record['sha256']).read_text())
    reader.require(record['sha256']==reader.sha(record['path'])
        and policy['declared_before_sustained_candidate_run']
        and policy['continuous_postwarmup_seconds']==600
        and policy['average_useful_MFU_lower_bound_strictly_greater_than_pct']==25
        and policy['all_ten_one_minute_windows_reported']
        and policy['individual_minute_target_required'] is False,
        'Prospective25-percent policy changed')
    report=group2.analyze(job)
    passed,error=measured25(report,launch['uuids'])
    report.update(sustained_average25_measured=passed,average25_coverage_error=error,
        measurement_policy25=record,readout25_sha256=reader.sha(__file__))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert not args.output.exists()
    report=analyze(args.closed);args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print({k:report[k] for k in ('sustained_average25_measured','failures','average25_coverage_error')})
    raise SystemExit(0 if report['sustained_average25_measured'] else 1)
