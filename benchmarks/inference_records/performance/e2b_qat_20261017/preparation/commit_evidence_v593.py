"""Commit and byte-verify only the fully closed native and K16 evidence scopes."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_prefill32768_graph640_mem97_wm3_fd_v583'


if __name__ == '__main__':
    os.chdir(ROOT)
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:1]))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    subprocess.run(['ionice','-c','3','-p',str(os.getpid())],check=True,capture_output=True)
    work = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_git_v593')
    work.mkdir()
    manifest = json.loads((PREP/'complete_evidence_file_manifest_v592.json').read_text())
    assert manifest['passed'] and not manifest['missing_attempts']
    files = set(manifest['files'])
    files.update(str(path.relative_to(ROOT)) for path in
        (BASE/'preparation/global_attention_K16_source_v585').rglob('*') if path.is_file())
    for arch in ('sm120','sm89'):
        files.update(str(path.relative_to(ROOT)) for path in
            (BASE/f'runs_global_K16_{arch}_v590').rglob('*') if path.is_file())
    files.update([str((PREP/'RESULTS_v592.md').relative_to(ROOT)),str(Path(__file__).relative_to(ROOT))])
    files = sorted(files)
    assert all((ROOT/path).is_file() and not (ROOT/path).is_symlink() for path in files)
    assert all('\n' not in path and '"' not in path and '\\' not in path for path in files)
    nul = b''.join(path.encode()+b'\0' for path in files)
    pathspec = work/'paths.nul';pathspec.write_bytes(nul)
    git = ['git','-c','gc.auto=0','-c','pack.threads=1','-c','index.threads=1',
        '-c','core.preloadIndex=false','-c','core.packedGitWindowSize=16m','-c','core.packedGitLimit=64m']
    assert not (ROOT/'.git/index.lock').exists(),'Preserve the active shared index lock'
    ignored = subprocess.run(git+['check-ignore','-z','--stdin'],input=nul,capture_output=True)
    assert ignored.returncode in (0,1) and not ignored.stdout,ignored.stdout[:2000]
    expected = subprocess.run(git+['hash-object','--no-filters','--stdin-paths'],
        input='\n'.join(files)+'\n',text=True,capture_output=True,check=True,timeout=180).stdout
    (work/'expected_blob_ids.txt').write_text(expected)
    with (work/'commit.log').open('x') as log:
        for command in [['add','--pathspec-from-file='+str(pathspec),'--pathspec-file-nul'],
                        ['commit','--only','-m','Retain audited47.57percent native screen and rejected full-value attention',
                         '--pathspec-from-file='+str(pathspec),'--pathspec-file-nul']]:
            result = subprocess.run(git+command,stdout=log,stderr=subprocess.STDOUT,timeout=270)
            if result.returncode:
                print(json.dumps(dict(passed=False,returncode=result.returncode,log=str(work/'commit.log'))))
                raise SystemExit(result.returncode)
    commit = subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()
    actual = subprocess.run(git+['cat-file','--batch-check=%(objectname) %(objecttype)'],
        input=''.join(f'{commit}:{path}\n' for path in files),text=True,capture_output=True,check=True,timeout=180).stdout
    (work/'actual_blob_ids.txt').write_text(actual)
    expected_rows,actual_rows = expected.splitlines(),actual.splitlines()
    assert len(expected_rows)==len(actual_rows)==len(files)
    mismatches = [path for path,left,right in zip(files,expected_rows,actual_rows,strict=True) if right!=left+' blob']
    proof = dict(passed=not mismatches,commit=commit,verified_files=len(files),
        native_manifest_files=manifest['retained_file_count'],attempts=manifest['attempts'],
        snapshots=manifest['snapshots'],payload_checks=manifest['payload_checks'],payload_bytes=manifest['payload_bytes'],
        mismatches=mismatches,expected_blob_list_sha256=hashlib.sha256(expected.encode()).hexdigest(),
        actual_blob_list_sha256=hashlib.sha256(actual.encode()).hexdigest(),
        paths_nul_sha256=hashlib.sha256(nul).hexdigest(),work=str(work),
        scope='Every enumerated native583 completed/partial record plus closed K16 operation/CPU records has the raw local-file Git blob ID in this exact commit. Other staged work remains outside the scoped commit. No runtime/model/data/cache cleanup or quality promotion.')
    with (PREP/'complete_evidence_git_verification_v593.json').open('x') as stream:
        stream.write(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))
    assert proof['passed']
