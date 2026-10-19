"""Checkpoint complete rejected inference evidence; preserve other staged work."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
BASE=HERE.parent
PREP=HERE/'native_prefill32768_mem97_fd_v550'
WORK=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_commit_v563')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def retain(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copyfile(source,target)
    assert sha(target)==sha(source)


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    started=time.monotonic();WORK.mkdir()
    closed=read(PREP/'closed_rejection_v560.json')
    assert closed['qualification_rejected'] and closed['qualified_MFU_pct'] is None
    assert closed['forensic_checks_completed'] and not closed['valid_short_screen']
    run=Path(closed['run']);record=BASE/'runs_native_prefill32768_mem97_fd_v550'/run.name
    queue=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
    sources={};verified=set()
    labels=[('GPU550','adk-e2b-qat-native-P32768-mem97-fd4096-20261019-v550'),
        ('CPU558','adk-e2b-qat-native-P32768-mem97-fd4096-closure-CPU-20261019-v558'),
        ('CPU560','adk-e2b-qat-native-P32768-mem97-fd4096-rejection-CPU-20261019-v560')]
    for tag,label in labels:
        job=queue/label;manifest=read(job/'job.json');receipt=read(job/'receipt.json')
        assert receipt['exit_code']==(1 if tag=='CPU558' else 0) and not receipt['timed_out']
        sources[tag]=manifest['source_sha256']
        for digest in set(sources[tag].values()):
            if digest in verified:continue
            original=job/'sources'/digest;assert sha(original)==digest
            retain(original,record/'source_snapshots'/digest);verified.add(digest)
        if tag.startswith('CPU'):
            target=record/'audit_queues'/tag
            for name in ['job.json','launch.json','receipt.json','log.txt']:
                retain(job/name,target/name)
            if (job/'worker/completion.json').exists():retain(job/'worker/completion.json',target/'completion.json')
            retain(job/'receipt.json',PREP/f'{tag}_receipt.json')
            retain(job/'log.txt',PREP/f'{tag}.log')
    write(record/'queue_source_manifests_v563.json',sources)
    index=read(record/'episode_evidence_index.json');files=set();directories=set()
    for row in index['snapshots']:
        manifest=ROOT/row['manifest'];data=read(manifest)
        assert data['snapshot_sha256']==row['snapshot_sha256']
        directories.add(manifest.parent.relative_to(ROOT));files.add(manifest.relative_to(ROOT))
        for item in data['files'].values():
            digest=hashlib.sha256();size=0
            for name in item['stored_paths']:
                path=manifest.parent/name
                assert path.is_relative_to(ROOT/'benchmarks/inference_records/episodes/external')
                assert path.is_file() and not path.is_symlink();files.add(path.relative_to(ROOT))
                with path.open('rb') as stream:
                    while chunk:=stream.read(4*2**20):digest.update(chunk);size+=len(chunk)
            assert digest.hexdigest()==item['sha256'] and size==item['bytes']
    external_count=len(files)
    for path in record.rglob('*'):
        if path.is_file():assert not path.is_symlink();files.add(path.relative_to(ROOT))
    names=sorted(map(str,files));assert all('\n' not in p for p in names)
    (WORK/'files.nul').write_bytes(b'\0'.join(p.encode() for p in names)+b'\0')
    commit_paths=sorted(map(str,directories|{record.relative_to(ROOT),PREP.relative_to(ROOT),Path(__file__).relative_to(ROOT)}))
    (WORK/'commit_paths.nul').write_bytes(b'\0'.join(p.encode() for p in commit_paths)+b'\0')
    write(PREP/'evidence_commit_v563.json',dict(qualified_MFU_pct=None,attempts=index['attempts'],
        indexed_snapshot_references=len(index['snapshots']),unique_snapshot_directories=len(directories),
        external_files=external_count,all_retained_files=len(files),retained_file_bytes=sum((ROOT/p).stat().st_size for p in files),
        unique_queue_source_blobs_verified=len(verified),queue_source_pins={k:len(v) for k,v in sources.items()},
        original_positive_exit=1,forensic_exit=0,payload_SHA256_verified=True,
        scheduling='SCHED_IDLE plus inherited idle IO class',RAM_limit_MiB=1536,
        started_utc=datetime.now(timezone.utc).isoformat(),work=str(WORK),
        scope='Complete rejected inference evidence including every completed/partial attempt, model call, '
            'trajectory, CLI event, generated patch and grade, plus exact GPU/CPU queued inputs. '
            'No weights, caches, runtime workspaces, credentials or reference/verifier patches copied.'))
    print(json.dumps(dict(payloads_verified=True,external_files=external_count,all_retained_files=len(files))),flush=True)
    git=['git','-c','gc.auto=0','-c','pack.threads=1']
    with (WORK/'commit.log').open('x') as log:
        for command in [git+['add','--pathspec-from-file='+str(WORK/'commit_paths.nul'),'--pathspec-file-nul'],
            git+['diff','--cached','--check','--',str(Path(__file__).relative_to(ROOT))],
            git+['commit','--quiet','--only','-m','Retain complete rejected memory97 inference evidence and both strict audit outcomes','--',*commit_paths]]:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise SystemExit(result.returncode)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    write(WORK/'commit.json',dict(commit=commit))
    hashes=subprocess.check_output(['git','hash-object','--no-filters','--stdin-paths'],input='\n'.join(names)+'\n',text=True).splitlines()
    rows=subprocess.check_output(['git','cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize)'],
        input=''.join(f'{commit}:{p}\n' for p in names),text=True).splitlines()
    assert len(hashes)==len(rows)==len(names)
    for name,digest,row in zip(names,hashes,rows):
        actual,kind,size=row.split();assert actual==digest and kind=='blob' and int(size)==(ROOT/name).stat().st_size,name
    proof=dict(passed=True,commit=commit,retained_files_verified=len(names),external_files_verified=external_count,
        exact_Git_blob_hashes=True,all_blob_sizes_match=True,filters_bypassed=True,
        completed_monotonic=time.monotonic(),elapsed_seconds=time.monotonic()-started,
        qualified_MFU_pct=None,scope='Every indexed external snapshot artifact and all retained run/queue inputs '
            'are byte-exact in this specific commit. Original positive rejection and failed preparations remain; '
            'no repaired-work or quality qualification.')
    write(PREP/'evidence_git_coverage_v563.json',proof)
    print(json.dumps(proof),flush=True)
