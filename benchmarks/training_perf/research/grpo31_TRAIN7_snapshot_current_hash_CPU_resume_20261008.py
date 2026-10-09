"""Default-off single current snapshot hash; reuse unchanged retained reset evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SNAPSHOT = ROOT / 'data/snapshots/fastapi_13786.tgz'
SNAPSHOT_SHA = 'f6a2b3fe75e54cac68642f542932a236c9d95502b7cecf7444a401ccc59bc7a6'
EVIDENCE = HERE / 'e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json'
EVIDENCE_SHA = '7d2efccdcce86ba6a8958850c7ac97319ab420ce2b8d155afbd7db76d0129ab4'
UPSTREAM = HERE / 'e2b-fastapi13786-upstream-commit-resume-20261008-v1.json'
UPSTREAM_SHA = 'ad648007e1e69c30f6ca3d60cfd1b40d9af5634e1a46aae8247c7c1388b9eb11'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): value.update(block)
    return value.hexdigest()


def stat(path):
    value = Path(path).stat()
    return dict(size=value.st_size,device=value.st_dev,inode=value.st_ino,
                mtime_ns=value.st_mtime_ns,ctime_ns=value.st_ctime_ns)


def execute(output):
    if output.exists() or output.parent != HERE: raise ValueError('Append-only output required')
    if sorted(os.sched_getaffinity(0)) != [45] or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Exact CPU45 and empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
    started = time.monotonic()
    result = dict(schema='grpo31_TRAIN7_current_snapshot_hash_CPU_v1',status='FAILED',
        decision='Bind the already prescribed task7 archive to retained published/upstream-tree evidence before original rollout.',
        declared_cost=dict(CPU=[45],math_threads=1,hard_AS_bytes=512*1024**2,
            max_RSS_bytes=256*1024**2,external_timeout_seconds=120,archive_SHA_passes=1),
        no_extraction_reset_Docker_GPU_HTTP_framework=True,no_task_outcomes_read=True,
        repeated_tree_proof=False,source_sha256=sha(__file__))
    try:
        if sha(EVIDENCE)!=EVIDENCE_SHA or sha(UPSTREAM)!=UPSTREAM_SHA:
            raise ValueError('Retained reset/upstream source changed')
        witness=json.loads(EVIDENCE.read_text()); upstream=json.loads(UPSTREAM.read_text())
        if not (witness['instance_id']=='fastapi_13786'
          and witness['snapshot']==dict(path=str(SNAPSHOT),sha256=SNAPSHOT_SHA)
          and witness['published_tree']==witness['upstream_tree']==upstream['tree']['sha']
          and witness['original_base_commit']==upstream['sha']):
            raise ValueError('Retained archive/upstream/base evidence differs')
        before=stat(SNAPSHOT); actual=sha(SNAPSHOT); after=stat(SNAPSHOT)
        if actual!=SNAPSHOT_SHA or before!=after or before['size']!=225016644:
            raise ValueError('Current archive is not unchanged retained snapshot')
        result.update(status='PASS',snapshot=dict(path=str(SNAPSHOT),sha256=actual,
            before_stat=before,after_stat=after),retained_reset_evidence=dict(path=str(EVIDENCE),sha256=EVIDENCE_SHA),
            retained_primary_upstream=dict(path=str(UPSTREAM),sha256=UPSTREAM_SHA),
            instance_id=witness['instance_id'],task_number=7,
            original_base_commit=witness['original_base_commit'],published_HEAD=witness['published_HEAD'],
            published_tree=witness['published_tree'],upstream_tree=witness['upstream_tree'],
            unchanged_archive_witness_reused=True,new_worktree_cleanliness_check=False)
    except BaseException as error: result['first_error']=type(error).__name__+': '+str(error)
    result.update(elapsed_seconds=time.monotonic()-started,CPU_affinity=sorted(os.sched_getaffinity(0)),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        current_process_status=Path('/proc/self/status').read_text(),
        framework_imports=[name for name in ('torch','numpy','vllm','transformers','triton') if name in sys.modules])
    if result['framework_imports']: result.update(status='FAILED',first_error='Unexpected framework import')
    with output.open('x') as stream: json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=result['status'],output=str(output),sha256=sha(output),elapsed_seconds=result['elapsed_seconds'])))
    return 0 if result['status']=='PASS' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run: print('DEFAULT_OFF');return 0
    if args.output is None: raise ValueError('Explicit output required')
    return execute(args.output.resolve())


if __name__=='__main__': raise SystemExit(main())
