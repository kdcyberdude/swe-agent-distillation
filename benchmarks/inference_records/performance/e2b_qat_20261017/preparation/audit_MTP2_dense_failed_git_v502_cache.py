"""Verify every closed MTP2 evidence file against its exact committed Git blob."""
import hashlib
import json
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[5]
PREP = Path(__file__).resolve().parent / 'native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'
REVISION = 'eff8ba6f804f97f21e0f77e3731048508a4ec144'


if __name__ == '__main__':
    signal.alarm(180)
    manifest_path = PREP / 'complete_evidence_file_manifest_v502_cache.json'
    manifest = json.loads(manifest_path.read_text())
    paths = manifest['files']
    assert len(paths) == len(set(paths)) == manifest['retained_file_count']
    revision = subprocess.check_output(['git', 'rev-parse', REVISION + '^{commit}'],
                                       cwd=ROOT, text=True, timeout=10).strip()
    assert len(revision) == 40
    for name in paths:
        assert '\n' not in name and '\r' not in name and '\0' not in name
        path = ROOT / name
        assert path.is_relative_to(ROOT / 'benchmarks/inference_records')
        assert not path.is_symlink() and path.is_file()
    # One persistent Git process avoids thousands of directory pathspec matches
    # against the shared index. Every exact revision:path must resolve to a blob.
    process = subprocess.run(['git', 'cat-file', '--batch-check=%(objectname) %(objecttype) %(objectsize)'],
        cwd=ROOT, input=''.join(revision + ':' + name + '\n' for name in paths),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120, check=True)
    rows = process.stdout.splitlines()
    assert len(rows) == len(paths)
    total = 0
    for name, row in zip(paths, rows, strict=True):
        expected, kind, size_text = row.split()
        assert kind == 'blob'
        path = ROOT / name
        size = path.stat().st_size
        assert size == int(size_text), name
        digest = hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        assert digest.hexdigest() == expected, name
        total += size
    report = dict(passed=True, commit=revision, files=len(paths), bytes=total,
        all_manifest_files_present_in_commit=True, all_current_bytes_match_committed_blobs=True,
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        verification_method='Exact revision:path batch lookup and independent streamed Git blob hashes',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Every manifest-listed failed-screen MTP2 completed/partial snapshot, payload, successful CPU audit '
              'and retained preparation matches the exact committed tree. Raw hardware/tensors '
              'remain on Alex. Git identity does not add numerical, sustained, quality or MFU qualification.')
    with (PREP / 'complete_evidence_git_verification_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
