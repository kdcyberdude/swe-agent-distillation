"""Verify every closed MTP1 evidence file against its exact committed Git blob."""
import hashlib
import json
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[5]
PREP = Path(__file__).resolve().parent / 'native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache'
REVISION = '9b803a519efaf90781d84fd59a599533e346af7a'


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
    # Walk the scoped committed trees once; retain exact path/type/size bindings.
    wanted = set(paths)
    roots = {'benchmarks/inference_records/episodes/external'}
    for name in paths:
        if name.startswith('benchmarks/inference_records/episodes/external/'):
            continue
        parts = name.split('/')
        roots.add('/'.join(parts[:6] if parts[4]=='preparation' else parts[:5]))
    process = subprocess.Popen(['git','ls-tree','-r','-l','-z',revision,'--',*sorted(roots)],
        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    found, pending = {}, b''
    try:
        while True:
            block = process.stdout.read(1024*1024)
            if not block:
                break
            records = (pending+block).split(b'\0')
            pending = records.pop()
            for record in records:
                metadata, encoded = record.split(b'\t',1)
                name = encoded.decode()
                if name in wanted:
                    mode, kind, oid, size = metadata.decode().split()
                    assert name not in found and mode in ('100644','100755')
                    assert kind=='blob' and int(size)>=0
                    found[name] = oid+' '+kind+' '+size
        assert not pending
        stderr = process.stderr.read()
        assert process.wait(timeout=120)==0,stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
    assert set(found)==wanted
    rows = [found[name] for name in paths]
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
        verification_method='Scoped committed-tree inventory with exact path/type/size bindings and independent streamed Git blob hashes',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Every manifest-listed native-one-draft short-screen completed/partial snapshot, payload, successful CPU audit '
              'and retained preparation matches the exact committed tree. Raw hardware/tensors '
              'remain on Alex. Git identity does not add numerical, sustained, quality or MFU qualification.')
    with (PREP / 'complete_evidence_git_verification_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
