"""Verify the exact committed evidence with one scoped tree traversal."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess

ROOT = Path(__file__).resolve().parents[5]
PREP = Path(__file__).parent/'native_prefill32768_graph640_mem97_wm3_fd_v583'


if __name__ == '__main__':
    os.chdir(ROOT)
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[-2:-1]))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    prior = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_git_v594')
    work = prior.with_name('evidence_tree_v596');work.mkdir()
    paths = (prior/'file_paths.nul').read_bytes().split(b'\0')[:-1]
    scopes = (prior/'scope_paths.nul').read_bytes().split(b'\0')[:-1]
    expected = (prior/'expected_blob_ids.txt').read_text().splitlines()
    assert len(paths)==len(expected)
    with (prior/'commit.log').open() as stream: header = next(stream)
    short = re.search(r' ([0-9a-f]{7,40})\]',header).group(1)
    git = ['git','-c','gc.auto=0','-c','pack.threads=1','-c','index.threads=1',
        '-c','core.preloadIndex=false','-c','core.packedGitWindowSize=16m','-c','core.packedGitLimit=64m']
    commit = subprocess.check_output(git+['rev-parse',short],text=True).strip()
    tree = subprocess.check_output(git+['ls-tree','-r','-z','--full-tree',commit,'--',
        *[path.decode() for path in scopes]],timeout=180)
    (work/'scoped_tree.nul').write_bytes(tree)
    actual = {}
    for row in tree.split(b'\0')[:-1]:
        fields,path = row.split(b'\t',1);mode,kind,digest = fields.split()
        assert kind==b'blob' and mode in (b'100644',b'100755') and path not in actual
        actual[path] = digest.decode()
    assert set(paths)==set(actual),(len(paths),len(actual))
    mismatches = [path.decode() for path,digest in zip(paths,expected,strict=True) if actual[path]!=digest]
    result = dict(passed=not mismatches,commit=commit,verified_files=len(paths),verified_scopes=len(scopes),
        mismatches=mismatches,expected_blob_list_sha256=hashlib.sha256((prior/'expected_blob_ids.txt').read_bytes()).hexdigest(),
        scoped_tree_sha256=hashlib.sha256(tree).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='One traversal of the exact evidence commit and explicit verified snapshot/cohort scopes; all raw local-file Git blob IDs agree. No repeated commit:path lookup, new evidence generation, shared-index mutation or cleanup.')
    with (PREP/'complete_evidence_git_verification_v596.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));assert result['passed']
