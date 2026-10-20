"""Commit the independently closed MTP1 FP32-head model witness, not quality."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
PLAN = HERE / 'MTP1_head_canonical_route_v502_cache'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(output):
    output.mkdir(parents=True)
    retained = read(PLAN / 'complete_retention.json')
    assert retained['passed'] and retained['head_bytes_independently_verified']
    assert read(PLAN / 'closed_audit_v502_cache.json')['joint_MTP1_M32_witness_passed']
    recipe = read(PLAN / 'CPU_retention_job.json')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / recipe['label']
    receipt = read(job / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    retain = runpy.run_path(str(HERE / 'retain_closed_setup_v490.py'))['retain']
    archive = retain(recipe['label'], 'runs_MTP1_head_canonical_retention_CPU_v502_cache')
    assert archive['exit_code'] == 0
    large = {row['original_local_copy']: row for row in retained['raw_ledger_git_reconstructions'].values()}
    for name, row in large.items():
        digest = hashlib.sha256()
        total = 0
        for part in row['stored_paths']:
            path = ROOT / part
            assert path.stat().st_size <= 64 * 2**20
            with path.open('rb') as stream:
                while block := stream.read(2**20):
                    digest.update(block)
                    total += len(block)
        assert total == row['bytes'] and digest.hexdigest() == row['sha256'], name
    directories = [PLAN, BASE / archive['name'], BASE / retained['CPU_archive']['name'],
        *[BASE / f'runs_MTP1_head_canonical_paired_{arch}_v502_cache' for arch in ('sm120', 'sm89')]]
    sources = [Path(__file__), ROOT / 'benchmarks/training_perf/inference_adk_qat_mtp1_head_canonical_model_git.py',
        ROOT / 'benchmarks/training_perf/inference_adk_qat_mtp1_head_canonical_retention.py']
    files = set(sources)
    for directory in directories:
        for path in directory.rglob('*'):
            if not path.is_file():
                continue
            assert not path.is_symlink()
            if path.stat().st_size > 64 * 2**20:
                assert str(path.relative_to(ROOT)) in large
            else:
                files.add(path)
    manifest = PLAN / 'complete_model_evidence_manifest.json'
    files.add(manifest)
    with manifest.open('x') as stream:
        json.dump(dict(passed=True, files=sorted(str(p.relative_to(ROOT)) for p in files),
            large_file_reconstructions=large,
            scope='Complete actual native MTP1 FP32-head/BF16-body/draft joint model witness, '
                  'all original five-case outputs/stops, ten-response target work, exact canonical '
                  'head bytes and independent CPU checks. No productionB128/graphs, full frozen '
                  'quality, task accuracy or sustained MFU qualification.'), stream, indent=2)
        stream.write('\n')
    assert not (ROOT / '.git/index.lock').exists(), 'Preserve another Git writer'
    pathspec = output / 'exact_paths.nul'
    pathspec.write_bytes(b'\0'.join(str(p.relative_to(ROOT)).encode() for p in sorted(files)) + b'\0')
    git = ['git', '-c', 'core.compression=1', '-c', 'pack.threads=1', '-c', 'gc.auto=0', '-c', 'maintenance.auto=false']
    subprocess.run(git + ['add', '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'], cwd=ROOT, check=True)
    subprocess.run(git + ['commit', '--quiet', '--only', '-m', 'Retain qualified native MTP1 FP32-head model witness',
        '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'], cwd=ROOT, check=True)
    revision = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', str(manifest)], cwd=ROOT, text=True).strip()
    raw = subprocess.check_output(['git', 'ls-tree', '-r', '-l', '-z', revision, '--', *map(str, directories + sources)], cwd=ROOT)
    wanted = {str(p.relative_to(ROOT)) for p in files}
    found = {}
    for row in raw.split(b'\0'):
        if not row:
            continue
        header, name = row.split(b'\t', 1)
        name = name.decode()
        if name in wanted:
            mode, kind, oid, size = header.split()
            assert kind == b'blob' and mode in (b'100644', b'100755')
            found[name] = (oid, int(size))
    assert set(found) == wanted, sorted(wanted - set(found))
    for name, (oid, size) in found.items():
        path = ROOT / name
        assert path.stat().st_size == size
        digest = hashlib.sha1(b'blob ' + str(size).encode() + b'\0')
        with path.open('rb') as stream:
            while block := stream.read(2**20):
                digest.update(block)
        assert digest.hexdigest().encode() == oid, name
    report = dict(passed=True, commit=revision, files=len(files), bytes=sum(size for _, size in found.values()),
        all_current_bytes_match_committed_blobs=True, joint_model_witness_passed=True,
        canonical_head_bytes_verified=True, full_quality_qualified=False, sustained45_qualified=False)
    for path in (PLAN / 'complete_model_git_verification.json', output / 'completion.json'):
        with path.open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
