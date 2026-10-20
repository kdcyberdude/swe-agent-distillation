"""Retry the scoped evidence commit after retaining a shared-index contention failure."""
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
    old=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_git_v614')
    work=old.with_name('evidence_git_v615');work.mkdir()
    log=(old/'commit.log').read_text()
    assert 'index.lock' in log and 'File exists' in log
    failure=PREP/'Git_contention_v615.json'
    with failure.open('x') as stream:
        stream.write(json.dumps(dict(previous_script=str(Path(__file__).with_name('commit_failed_profile_v614.py')),
            previous_log=log,previous_log_sha256=hashlib.sha256(log.encode()).hexdigest(),
            cause='Another thread acquired the shared Git index between our successful add and scoped commit.',
            remedy='Preserve all staging and locks. Retry the same verified scope after the lock is released; '
                   'recompute raw blob IDs and retain this failed attempt.'),indent=2)+'\n')
    files={path.decode() for path in (old/'file_paths.nul').read_bytes().split(b'\0')[:-1]}
    files.update([str(failure.relative_to(ROOT)),str(Path(__file__).relative_to(ROOT))])
    scopes={path.decode() for path in (old/'scope_paths.nul').read_bytes().split(b'\0')[:-1]}
    scopes.add(str(Path(__file__).relative_to(ROOT)))
    for scope in scopes:
        directory=ROOT/scope
        if directory.is_dir():assert all(str(path.relative_to(ROOT)) in files for path in directory.rglob('*') if path.is_file())
    files=sorted(files);scopes=sorted(scopes)
    pathspec=work/'scope_paths.nul';pathspec.write_bytes(b''.join(path.encode()+b'\0' for path in scopes))
    (work/'file_paths.nul').write_bytes(b''.join(path.encode()+b'\0' for path in files))
    git=['git','-c','gc.auto=0','-c','pack.threads=1','-c','index.threads=1','-c','core.preloadIndex=false',
         '-c','core.packedGitWindowSize=16m','-c','core.packedGitLimit=64m']
    assert not (ROOT/'.git/index.lock').exists(),'Preserve the active shared index lock'
    expected=subprocess.run(git+['hash-object','--no-filters','--stdin-paths'],input='\n'.join(files)+'\n',
        text=True,capture_output=True,check=True,timeout=180).stdout.splitlines()
    (work/'expected_blob_ids.txt').write_text('\n'.join(expected)+'\n')
    with (work/'commit.log').open('x') as stream:
        for command in [['add','--force','--pathspec-from-file='+str(pathspec),'--pathspec-file-nul'],
                        ['commit','--quiet','--only','-m','Retain rejected warmup profile and corrected MTP2 audit sources',
                         '--pathspec-from-file='+str(pathspec),'--pathspec-file-nul']]:
            subprocess.run(git+command,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=270)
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
    manifest=json.loads((PREP/'complete_evidence_file_manifest_v613.json').read_text())
    result=dict(passed=not mismatches,commit=commit,verified_files=len(files),verified_scopes=len(scopes),
        attempts=manifest['attempts'],snapshots=manifest['snapshots'],payload_checks=manifest['payload_checks'],
        payload_bytes=manifest['payload_bytes'],mismatches=mismatches,work=str(work),
        scope='Every verified failed-profile payload/source/CPU receipt plus prepared strict MTP2 profile closure '
              'matches raw local-file Git blob IDs in this commit. Shared-index contention retained; staging/locks preserved.')
    with (PREP/'complete_evidence_git_verification_v615.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));assert result['passed']
