"""Verify every declared one-draft model record/source against its committed blob."""
import hashlib
import json
from pathlib import Path
import signal
import subprocess

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/MTP1_M32_current_v502_cache'
REVISION='59327361ef28dfe3c6149980da38c168666374fb'


if __name__=='__main__':
    signal.alarm(120)
    manifest=PREP/'complete_evidence_file_manifest.json'
    data=json.loads(manifest.read_text());paths=data['files'];wanted=set(paths)
    assert len(paths)==len(wanted)==data['retained_file_count']
    roots=[PREP,BASE/'runs_MTP1_M32_paired_sm120_v502_cache',BASE/'runs_MTP1_M32_paired_sm89_v502_cache',
           BASE/'runs_MTP1_current_M32_closure_CPU_v502_cache']
    scoped={str(p.relative_to(ROOT)) for p in roots}
    for name in paths:
        path=ROOT/name
        assert path.is_file() and not path.is_symlink()
        assert path.is_relative_to(ROOT/'benchmarks')
        if not any(path.is_relative_to(r) for r in roots):scoped.add(name)
    payload=subprocess.check_output(['git','ls-tree','-r','-l','-z',REVISION,'--',*sorted(scoped)],
        cwd=ROOT,timeout=60)
    found={}
    for row in payload.split(b'\0'):
        if not row:continue
        meta,encoded=row.split(b'\t',1);name=encoded.decode()
        if name not in wanted:continue
        mode,kind,oid,size=meta.decode().split()
        assert name not in found and mode in ('100644','100755') and kind=='blob'
        found[name]=(oid,int(size))
    assert set(found)==wanted
    total=0
    for name in paths:
        path=ROOT/name;oid,size=found[name];assert path.stat().st_size==size
        digest=hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        assert digest.hexdigest()==oid,name
        total+=size
    report=dict(passed=True,commit=REVISION,files=len(paths),bytes=total,
        all_manifest_files_present_in_commit=True,all_current_bytes_match_committed_blobs=True,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Every listed original model response/log/active-ledger/source snapshot, independent CPU job, '
              'preparation and new observer/runtime/admission source matches the exact committed blob. '
              'Raw unused padded ledgers remain on Alex; Git identity adds no serving or benchmark-quality qualification.')
    with (PREP/'complete_evidence_git_verification.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
