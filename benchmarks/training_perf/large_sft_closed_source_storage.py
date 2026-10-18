"""Consolidate byte-identical large source snapshots in four closed jobs."""
import argparse,hashlib,json,os,resource,stat,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];Q=ROOT/'benchmarks/results/training_perf/gpu_queue'
CANONICAL='large-sft50-shared-apply-CPU-trace-correlation-gpu3-20261018-v2'
LABELS=('large-sft50-resident-NCCL-Marlin-trace-20261018-v1',
    'large-sft50-bounded-CPU-trace-correlation-gpu3-20261018-v2',
    'large-sft50-shared-apply-CPU-trace-correlation-gpu3-20261018-v1',
    'large-sft50-singleGPU3-windowed-NCCL-Marlin-trace-20261018-v3')
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with p.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def stamp(p):
    s=p.stat();return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,stat.S_IMODE(s.st_mode)
def closed(label):
    directory=Q/'jobs'/label;receipt=read(directory/'receipt.json');assert receipt['label']==label and 'exit_code' in receipt
    launch=read(directory/'launch.json');process=Path('/proc')/str(launch['pid'])
    assert not (process.exists() and process.joinpath('cmdline').read_bytes().split(b'\0')[:-1]==[v.encode() for v in launch['command']]),'Closed-job source has a matching live worker'
    return directory,read(directory/'job.json')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));began=time.monotonic();deadline=began+155
    args.output.mkdir(parents=True,exist_ok=False);journal=args.output/'verified_hardlink_replacements.jsonl'
    canonical,control=closed(CANONICAL);assert read(canonical/'receipt.json')['exit_code']==0
    allowed=set(control['source_sha256'].values());verified={};count=bytes_freed=0;skipped=[];error=None
    def log(record):
        with journal.open('a') as file:file.write(json.dumps(record)+'\n');file.flush();os.fsync(file.fileno())
    try:
        for label in LABELS:
            directory,job=closed(label)
            for digest in sorted(set(job['source_sha256'].values())&allowed):
                assert time.monotonic()<deadline,'155s bounded cleanup; retain incremental verified journal'
                source=canonical/'sources'/digest;target=directory/'sources'/digest
                assert not source.is_symlink() and not target.is_symlink()
                a,b=source.stat(),target.stat()
                if b.st_size<2**20 or (a.st_dev,a.st_ino)==(b.st_dev,b.st_ino):continue
                if b.st_nlink!=1 or a.st_dev!=b.st_dev or stat.S_IMODE(a.st_mode)!=stat.S_IMODE(b.st_mode):
                    skipped.append(dict(path=str(target),reason='already shared, other filesystem or different mode'));continue
                assert a.st_size==b.st_size
                if digest not in verified:
                    before=stamp(source);assert sha(source)==digest and stamp(source)==before,str(source)
                    verified[digest]=before
                before=stamp(target);assert sha(target)==digest and stamp(target)==before and stamp(source)==verified[digest],str(target)
                temporary=target.with_name(target.name+f'.dedup-{os.getpid()}');assert not temporary.exists()
                log(dict(kind='intent',target=str(target),canonical=str(source),sha256=digest,before_stat=before,allocated_bytes=b.st_blocks*512))
                os.link(source,temporary);os.replace(temporary,target)
                assert stamp(target)==verified[digest] and source.stat().st_ino==target.stat().st_ino
                count+=1;bytes_freed+=b.st_blocks*512
                log(dict(kind='completed',target=str(target),canonical=str(source),sha256=digest,reclaimed_allocated_bytes=b.st_blocks*512))
    except Exception as exception:error=f'{type(exception).__name__}: {exception}'
    result=dict(schema='large_sft_closed_source_storage_consolidation_v1',utc=datetime.now(timezone.utc).isoformat(),complete=error is None,error=error,
        canonical_job=CANONICAL,closed_candidate_jobs=list(LABELS),verified_large_duplicate_files_replaced=count,
        reclaimed_allocated_bytes=bytes_freed,reclaimed_GiB=bytes_freed/2**30,journal=dict(path=str(journal),sha256=sha(journal) if journal.exists() else None),
        all_logical_paths_and_exact_source_input_bytes_preserved=True,active_pending_job_snapshots_changed=False,
        downloaded_models_or_data_changed=False,training_state_or_failure_result_bytes_deleted=False,skipped=skipped,
        CPU_threads=1,AS_RAM_MiB=512,seconds=time.monotonic()-began)
    with (args.output/'result.json').open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(complete=result['complete'],reclaimed_GiB=result['reclaimed_GiB'],files=count,error=error)))
    if error:raise RuntimeError(error)
if __name__=='__main__':main()
