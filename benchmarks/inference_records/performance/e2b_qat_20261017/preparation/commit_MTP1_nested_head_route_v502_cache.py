"""Commit and byte-verify the frozen nested-head MTP1 diagnostic sources only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PLAN = HERE / 'MTP1_nested_head_route_v502_cache'
CODE = ROOT / 'benchmarks/training_perf'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(output):
    output.mkdir(parents=True)
    for name in ('sm120_job.json', 'sm89_job.json', 'CPU_closure_job.json'):
        job = json.loads((PLAN / name).read_text())
        for filename, expected in job['source_sha256'].items():
            assert sha(Path(filename)) == expected, filename
    old = HERE / 'MTP1_quality_mem96_goal45_v502_cache'
    proof = old / 'complete_evidence_git_verification_goal45.json'
    assert json.loads(proof.read_text())['passed']
    closed = old / 'Git_completion_receipts'
    closed.mkdir()
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-MTP1-quality-memory96-Git-CPU-20261020-v502-cache'
    meta = [proof]
    for name in ('launch.json', 'receipt.json', 'log.txt'):
        target = closed / name
        shutil.copyfile(job / name, target)
        meta.append(target)
    sources = [Path(__file__), HERE / 'audit_MTP1_nested_head_config_v502_cache.py',
        HERE / 'audit_MTP1_nested_head_config_v502_cache_v2.py',
        HERE / 'prepare_MTP1_nested_head_route_v502_cache.py',
        HERE / 'close_MTP1_nested_head_route_v502_cache.py',
        *[CODE / name for name in ('inference_adk_qat_mtp1_head_nested_worker.py',
            'inference_adk_qat_mtp1_head_nested_witness.py',
            'inference_adk_qat_mtp1_head_nested_close.py',
            'inference_adk_qat_mtp1_head_nested_freeze.py',
            'test_inference_adk_qat_mtp1_head_nested_route.py')]]
    files = set(meta + sources)
    for path in PLAN.rglob('*'):
        if path.is_file():
            assert not path.is_symlink() and path.stat().st_size < 64 * 2**20
            files.add(path)
    manifest = PLAN / 'prospective_commit_manifest.json'
    files.add(manifest)
    with manifest.open('x') as stream:
        json.dump(dict(passed=True, files=sorted(str(p.relative_to(ROOT)) for p in files),
            scope='Native nested-head CPU reproduction and controls, frozen MTP1 GPU recipes and '
                  'independent closure; all failed CPU attempts and prior failed-quality Git proof. '
                  'No GPU result, full quality or MFU qualification.'), stream, indent=2)
        stream.write('\n')
    assert not (ROOT / '.git/index.lock').exists(), 'Preserve another Git writer'
    pathspec = output / 'exact_paths.nul'
    pathspec.write_bytes(b'\0'.join(str(p.relative_to(ROOT)).encode() for p in sorted(files)) + b'\0')
    git = ['git', '-c', 'core.compression=1', '-c', 'pack.threads=1', '-c', 'gc.auto=0', '-c', 'maintenance.auto=false']
    for command in [['add', '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'],
        ['commit', '--quiet', '--only', '-m', 'Reproduce nested head config routing and freeze native MTP1 GPU proofs',
            '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul']]:
        subprocess.run(git + command, cwd=ROOT, check=True)
    revision = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', str(manifest)], cwd=ROOT, text=True).strip()
    raw = subprocess.check_output(['git', 'ls-tree', '-r', '-l', '-z', revision, '--',
        str(PLAN), *map(str, meta + sources)], cwd=ROOT)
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
        data = (ROOT / name).read_bytes()
        assert len(data) == size
        assert hashlib.sha1(b'blob ' + str(size).encode() + b'\0' + data).hexdigest().encode() == oid, name
    report = dict(passed=True, commit=revision, files=len(files), bytes=sum(size for _, size in found.values()),
        all_current_bytes_match_committed_blobs=True, three_recipes_source_pins_verified=True,
        GPU_jobs_submitted=False)
    for path in (PLAN / 'prospective_git_verification.json', output / 'completion.json'):
        with path.open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
