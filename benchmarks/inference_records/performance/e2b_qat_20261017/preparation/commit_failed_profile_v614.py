"""Commit the exact rejected-profile payload scope and verify it with one tree read."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_current_graphnode_nsys5_fd_v597'


if __name__=='__main__':
    os.chdir(ROOT)
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    subprocess.run(['ionice','-c','3','-p',str(os.getpid())],check=True,capture_output=True)
    work=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_git_v614')
    work.mkdir()
    manifest=json.loads((PREP/'complete_evidence_file_manifest_v613.json').read_text())
    assert manifest['passed'] and manifest['retention_only']
    records=[Path(path) for path in manifest['records']]
    prefixes=[PREP,*records,BASE/'preparation/native_MTP2_graphnode_nsys5_fd_v608']
    files=set(manifest['files'])
    for directory in prefixes:
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.update(str((BASE/'preparation'/name).relative_to(ROOT)) for name in (
        'derive_MTP2_profile_closure_v611.py','retain_and_audit_v608_node_profile.py',
        'retain_and_audit_v608_gpu.py','retain_and_audit_v612_node_failure.py',Path(__file__).name))
    snapshots={str(Path(row['manifest']).parent) for record in records
        for row in json.loads((record/'episode_evidence_index.json').read_text())['snapshots']}
    scopes={str(path.relative_to(ROOT)) for path in prefixes}|snapshots
    for path in files:
        if path.startswith('benchmarks/inference_records/episodes/external/'):
            assert '/'.join(Path(path).parts[:6]) in snapshots
        elif not any(path==str(prefix.relative_to(ROOT)) or path.startswith(str(prefix.relative_to(ROOT))+'/')
                     for prefix in prefixes):
            scopes.add(path)
    for scope in scopes:
        directory=ROOT/scope
        if directory.is_dir():
            assert all(str(path.relative_to(ROOT)) in files for path in directory.rglob('*') if path.is_file())
    files=sorted(files);scopes=sorted(scopes)
    assert all((ROOT/path).is_file() and not (ROOT/path).is_symlink() for path in files)
    assert not any(path.endswith('.safetensors') or '\n' in path for path in files)
    pathspec=work/'scope_paths.nul'
    pathspec.write_bytes(b''.join(path.encode()+b'\0' for path in scopes))
    (work/'file_paths.nul').write_bytes(b''.join(path.encode()+b'\0' for path in files))
    git=['git','-c','gc.auto=0','-c','pack.threads=1','-c','index.threads=1',
         '-c','core.preloadIndex=false','-c','core.packedGitWindowSize=16m','-c','core.packedGitLimit=64m']
    assert not (ROOT/'.git/index.lock').exists(),'Preserve the active shared index lock'
    expected=subprocess.run(git+['hash-object','--no-filters','--stdin-paths'],
        input='\n'.join(files)+'\n',text=True,capture_output=True,check=True,timeout=180).stdout.splitlines()
    (work/'expected_blob_ids.txt').write_text('\n'.join(expected)+'\n')
    with (work/'commit.log').open('x') as log:
        for command in [['add','--force','--pathspec-from-file='+str(pathspec),'--pathspec-file-nul'],
                        ['commit','--quiet','--only','-m','Retain rejected warmup profile and corrected MTP2 audit sources',
                         '--pathspec-from-file='+str(pathspec),'--pathspec-file-nul']]:
            subprocess.run(git+command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=270)
    # Resolve our own commit from the exact tree of the committed scoped blobs,
    # even if another thread commits immediately after this process.
    commit=subprocess.check_output(git+['log','-1','--format=%H','--',str(Path(__file__).relative_to(ROOT))],text=True).strip()
    tree=subprocess.check_output(git+['ls-tree','-r','-z','--full-tree',commit,'--',*scopes],timeout=180)
    (work/'scoped_tree.nul').write_bytes(tree)
    actual={}
    for row in tree.split(b'\0')[:-1]:
        fields,path=row.split(b'\t',1);mode,kind,digest=fields.split()
        assert kind==b'blob' and path.decode() not in actual
        actual[path.decode()]=digest.decode()
    assert set(actual)==set(files),(len(actual),len(files))
    mismatches=[path for path,digest in zip(files,expected,strict=True) if actual[path]!=digest]
    result=dict(passed=not mismatches,commit=commit,verified_files=len(files),verified_scopes=len(scopes),
        attempts=manifest['attempts'],snapshots=manifest['snapshots'],payload_checks=manifest['payload_checks'],
        payload_bytes=manifest['payload_bytes'],mismatches=mismatches,work=str(work),
        scope='Every verified failed-profile payload/source/CPU receipt plus prepared strict MTP2 profile closure '
              'matches raw local-file Git blob IDs in this commit. Other shared staging preserved. No cleanup or qualification.')
    with (PREP/'complete_evidence_git_verification_v614.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));assert result['passed']
