"""Fixed quality gates with an explicit reboot mount-device provenance audit."""
import argparse
import json
from pathlib import Path

try:
    from . import large_sft_group2_quality_pair as parent
except ImportError:
    import large_sft_group2_quality_pair as parent


def compare(control, candidate):
    require = parent.parent.quality.require
    reader = parent.parent.reader
    a, b = (arm['plan']['checkpoint_identity'] for arm in (control, candidate))
    aligned = {**a, 'stat': [b['stat'][0], *a['stat'][1:]], 'scope': b['scope']}
    require(aligned == b, 'Checkpoint identity changed beyond reboot device/scope')
    record = candidate['plan']['checkpoint_mount_refresh']
    require(record['sha256'] == reader.sha(record['path'])
        == candidate['plan']['source_sha256'].get(record['path']), 'Pinned mount refresh receipt required')
    receipt = json.loads(Path(record['path']).read_text())
    require(receipt['control_identity'] == a and receipt['current_identity'] == b
        and receipt['observed_stat'] == b['stat']
        and receipt['observed_header_sha256'] == b['header_sha256']
        and receipt['boot_id'], 'Reboot checkpoint provenance does not match')
    own = str(Path(__file__).resolve())
    require(candidate['plan']['source_sha256'].get(own) == reader.sha(own), 'Prelaunch mount quality reader required')
    report = parent.compare({**control, 'plan': {**control['plan'], 'checkpoint_identity': b}}, candidate)
    report.update(checkpoint_mount_refresh=record,
        checkpoint_identity_scope='Only mount device number and its explanatory scope aligned after reboot. Path, inode, byte size, mtime, header and every other recorded identity field match; no historical full-weight checksum claim.')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = compare(parent.parent.load_job(args.control), parent.load_job(args.candidate))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print({k: report[k] for k in ('bounded_five_update_quality_passed', 'heldout', 'control_nll', 'candidate_nll')})
    raise SystemExit(0 if report['bounded_five_update_quality_passed'] else 1)
