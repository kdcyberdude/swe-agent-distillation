"""Verify every manifest-listed watermark evidence file against the committed Git tree."""
import hashlib
import json
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parents[5]
PREP = Path(__file__).resolve().parent/'native_prefill32768_wm3_fd_v502_cache'
REVISION = '9914547d21f25a95a61d1c7c86808d53a99e8317'


if __name__ == '__main__':
    signal.alarm(180)
    manifest = json.loads((PREP/'complete_evidence_file_manifest_v502_cache.json').read_text())
    paths = Path('/tmp/gemma-swe-wm3-archive-v502-cache').read_bytes().split(b'\0')
    assert paths[-1] == b''
    command = ['git','ls-tree','-r','-z','--full-tree',REVISION,'--']
    data = subprocess.run(command+[path.decode() for path in paths[:-1]],cwd=ROOT,
                          check=True,stdout=subprocess.PIPE,timeout=120).stdout
    objects = {}
    for row in data.split(b'\0'):
        if not row:
            continue
        header, name = row.split(b'\t',1)
        mode, kind, digest = header.split()
        assert kind == b'blob' and mode in (b'100644',b'100755')
        objects[name.decode()] = digest.decode()
    assert len(manifest['files']) == len(set(manifest['files'])) == manifest['retained_file_count']
    total = 0
    for name in manifest['files']:
        path = ROOT/name
        assert path.is_relative_to(ROOT/'benchmarks/inference_records') and not path.is_symlink()
        assert name in objects, name
        size = path.stat().st_size
        digest = hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                digest.update(block)
        assert digest.hexdigest() == objects[name], name
        total += size
    report = dict(passed=True,commit=REVISION,files=len(manifest['files']),bytes=total,
        all_manifest_files_present_in_commit=True,all_current_bytes_match_committed_blobs=True,
        manifest_sha256=hashlib.sha256((PREP/'complete_evidence_file_manifest_v502_cache.json').read_bytes()).hexdigest(),
        scope='Exact manifest-listed closed watermark evidence, successful CPU audit and all indexed '
              'completed/partial attempt snapshots. Git content identity only; no additional '
              'performance, sustained, context occupancy or quality qualification.')
    with (PREP/'complete_evidence_git_verification_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
