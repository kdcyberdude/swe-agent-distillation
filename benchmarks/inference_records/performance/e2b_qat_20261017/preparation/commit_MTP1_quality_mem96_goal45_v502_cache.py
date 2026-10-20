"""Commit and independently byte-verify only this fixed quality/sustained-prep scope."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
PLAN = HERE/'MTP1_quality_mem96_goal45_v502_cache'
MAX_BYTES = 64*2**20


def read(path):return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main(output):
    output.mkdir(parents=True)
    pair = read(PLAN/'closed_pair.json')
    assert pair['passed'] and pair['evidence_complete']
    original = read(PLAN/'complete_files.json')
    for name, row in original['files'].items():
        path=ROOT/name;assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256'],name
    retain = runpy.run_path(str(HERE/'retain_closed_setup_v490.py'))['retain']
    archive_name = 'runs_quality_pair_retention_mem96_goal45_CPU_v502_cache'
    archive = retain('adk-e2b-qat-MTP1-quality-pair-retention-mem96-goal45-CPU-20261020-v502-cache',archive_name)
    assert archive['exit_code']==0
    directories=[PLAN,BASE/archive_name,*[BASE/a['name'] for a in pair['archives']],
        HERE/'quality_native_AA_energy_mem96_goal45_v502_cache',HERE/'quality_MTP1_energy_mem96_goal45_v502_cache']
    for name in ['quality_native_AA_energy_mem96_goal45_v502_cache','quality_MTP1_energy_mem96_goal45_v502_cache']:
        prep=HERE/name;spec=read(prep/'run_spec.json');closed=read(prep/'closed_audit_goal45_v502_cache.json')
        directories.append(Path(spec['records'])/Path(closed['run']).name)
    sources=[Path(__file__),HERE/'prepare_MTP1_sustained45_mem96_v502_cache.py',
        HERE/'retain_MTP1_quality_pair_mem96_goal45_v502_cache.py',
        HERE/'compare_MTP1_memory_quality_outputs_v502_cache.py',
        ROOT/'benchmarks/training_perf/inference_adk_qat_mtp1_quality_mem96_git.py',
        ROOT/'benchmarks/training_perf/inference_adk_qat_mtp1_quality_mem96_retention.py']
    files=set(sources)
    large=original['large_file_reconstructions']
    for directory in directories:
        for path in directory.rglob('*'):
            if not path.is_file():continue
            assert not path.is_symlink()
            if path.stat().st_size>MAX_BYTES:
                assert str(path.relative_to(ROOT)) in large,path
            else:files.add(path)
    manifest=PLAN/'complete_evidence_file_manifest_goal45.json';files.add(manifest)
    with manifest.open('x') as stream:json.dump(dict(passed=True,files=sorted(str(p.relative_to(ROOT)) for p in files),
        source_sha256=sha(Path(__file__)),large_file_reconstructions=large,CPU_self_archive=archive,
        scope='Complete predetermined native-AA/MTP1 quality outcomes, every original request/reply/grade/source '
              'and raw byte reconstruction, plus conditional unexecuted sustained source. No inference, regrading, '
              'new quality policy or sustained-result promotion.'),stream,indent=2);stream.write('\n')
    assert not (ROOT/'.git/index.lock').exists(),'Preserve another live Git writer'
    pathspec=output/'exact_paths.nul'
    pathspec.write_bytes(b'\0'.join(str(p.relative_to(ROOT)).encode() for p in sorted(files))+b'\0')
    git=['git','-c','core.compression=1','-c','pack.threads=1','-c','gc.auto=0','-c','maintenance.auto=false']
    subprocess.run(git+['add','--pathspec-from-file='+str(pathspec),'--pathspec-file-nul'],cwd=ROOT,check=True)
    subprocess.run(git+['commit','--quiet','--only','-m','Retain failed memory96 MTP1 quality pair and complete raw evidence',
        '--pathspec-from-file='+str(pathspec),'--pathspec-file-nul'],cwd=ROOT,check=True)
    revision=subprocess.check_output(['git','log','-1','--format=%H','--',str(manifest)],cwd=ROOT,text=True).strip()
    roots=list(map(str,directories+sources+[manifest]))
    raw=subprocess.check_output(['git','ls-tree','-r','-l','-z',revision,'--',*roots],cwd=ROOT)
    wanted={str(p.relative_to(ROOT)) for p in files};found={}
    for row in raw.split(b'\0'):
        if not row:continue
        header,name=row.split(b'\t',1);name=name.decode()
        if name in wanted:
            mode,kind,oid,size=header.split();assert kind==b'blob' and mode in (b'100644',b'100755')
            assert name not in found;found[name]=(oid,int(size))
    assert set(found)==wanted,sorted(wanted-set(found))
    total=0
    for name,(oid,size) in found.items():
        path=ROOT/name;assert path.stat().st_size==size
        digest=hashlib.sha1(b'blob '+str(size).encode()+b'\0')
        with path.open('rb') as stream:
            while block:=stream.read(2**20):digest.update(block)
        assert digest.hexdigest().encode()==oid,name
        total+=size
    result=dict(passed=True,commit=revision,files=len(files),bytes=total,
        all_current_bytes_match_exact_committed_blobs=True,manifest_sha256=sha(manifest),
        source_sha256=sha(Path(__file__)),candidate_frozen_quality_passed=pair['candidate_quality_passed'],
        sustained45_qualified=False,equivalent_quality_saving_qualified=False)
    for path in (PLAN/'complete_evidence_git_verification_goal45.json',output/'completion.json'):
        with path.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
