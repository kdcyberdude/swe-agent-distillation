"""Check private copy-on-write clone capability on the actual artifact filesystem."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def run(plan, output):
    spec = json.loads(plan.read_text())
    for name, expected in spec['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
    work = Path(spec['work'])
    assert work.is_relative_to('/alex/gemma_swe_artifacts')
    work.mkdir(); output.mkdir(parents=True, exist_ok=False)
    source, target = work / 'source.bin', work / 'private.bin'
    source.write_bytes(bytes(range(256)) * 4096)
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    result = subprocess.run(['/bin/cp', '--reflink=always', str(source), str(target)],
        text=True, capture_output=True, timeout=10)
    report = dict(passed=True, clone_supported=result.returncode == 0,
        exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
        work=str(work), original_sha256=original, bytes=source.stat().st_size,
        cp_version=subprocess.check_output(['/bin/cp', '--version'], text=True).splitlines()[0],
        filesystem=subprocess.check_output(['findmnt', '--target', str(work), '--noheadings', '--output', 'FSTYPE'], text=True).strip())
    if result.returncode == 0:
        assert hashlib.sha256(target.read_bytes()).hexdigest() == original
        assert source.stat().st_ino != target.stat().st_ino
        assert source.stat().st_nlink == target.stat().st_nlink == 1
        with target.open('r+b') as stream: stream.write(b'private mutation')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == original
        assert hashlib.sha256(target.read_bytes()).hexdigest() != original
        report.update(initial_bytes_equal=True, private_inodes=True, mutation_isolated=True)
    report['scope'] = ('Filesystem capability and byte/mutation isolation only. One synthetic1MiB '
        'file, no model/data/workspace mutation, performance or quality claim. Unsupported cloning '
        'is a valid diagnostic result; no fallback shared writable inode is allowed.')
    (output / 'clone.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); run(args.plan, args.output)
