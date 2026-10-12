"""Bounded archive-header listing only; no extraction, Docker or model work."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import tarfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ARCHIVE=ROOT/'data/snapshots/fastapi_11355.tgz'
OUTPUT=HERE/'baseline32k-small-grpo-task49-snapshot-capacity-v1.json'

def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not OUTPUT.exists()
    before=ARCHIVE.stat();began=time.monotonic();files=directories=other=total=rounded=0;largest=[]
    def deadline(*_):raise TimeoutError('Archive listing25s wall bound')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(25)
    try:
        with tarfile.open(ARCHIVE,mode='r|gz') as archive:
            for member in archive:
                assert files+directories+other<200000
                if member.isfile():
                    files+=1;total+=member.size;rounded+=((member.size+4095)//4096)*4096
                    largest.append((member.size,member.name));largest=sorted(largest,reverse=True)[:8]
                elif member.isdir():directories+=1;rounded+=4096
                else:other+=1
    finally:signal.alarm(0)
    after=ARCHIVE.stat();sig=lambda s:[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    assert sig(before)==sig(after)
    # At most reset+reference+empty trees, plus64MiB logs/receipts and10%
    # filesystem forecast margin. Actual owned-output guard remains separate.
    forecast=3*rounded+64*2**20
    result=dict(passed=True,archive=str(ARCHIVE),stable_stat=sig(after),compressed_bytes=after.st_size,
        regular_file_bytes=total,regular_files=files,directories=directories,other_entries=other,
        per_workspace_4KiB_block_forecast_bytes=rounded,three_workspace_plus_receipts_bytes=forecast,
        proposed_owned_output_limit_bytes=((forecast*110//100+2**20-1)//2**20)*2**20,
        retained_disk_floor_bytes=8*2**30,largest_regular_files=[dict(bytes=n,path=p) for n,p in largest],
        seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),archive_payload_extracted_bytes=0,
        archive_contents_arithmetic_or_framework_GPU_Docker_network_calls=0,
        forecast_scope='Conservative3 simultaneous ordinary extracted trees+64MiB receipts+10%margin; compressed input already exists. No actual extraction/control result or independent full-content SHA.',
        actual_controls_size=None,resource_cap_approved=False)
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({k:result[k] for k in ('regular_file_bytes','three_workspace_plus_receipts_bytes','proposed_owned_output_limit_bytes','seconds','peak_RSS_bytes')}))

if __name__=='__main__':main()
