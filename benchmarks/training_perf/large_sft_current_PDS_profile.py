"""Queue-owned controller for one fixed native P/dS Nsight Compute profile."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
METRICS='gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum'


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def validate(plan):
    assert plan['physical_gpu']==3 and plan['worker_seconds']==120 and plan['GPU_GiB']==12 and plan['host_GiB']==24
    assert plan['worker_script']==str(ART/'research_sources/large_sft50_profile_current_PDS_v1.py')
    assert plan['profiler']['path']=='/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu'
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    assert sha(plan['profiler']['path'])==plan['profiler']['sha256']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text());validate(plan)
    command=[plan['profiler']['path'],'--profile-from-start','off','--kernel-name-base','demangled',
        '--kernel-name','regex:.*sft_persistent_pds.*fused_kernel.*','--launch-count','1',
        '--replay-mode','kernel','--cache-control','none','--clock-control','none','--metrics',METRICS,
        '--csv','--log-file',str(args.output)+'.ncu.csv','--export',str(args.output)+'.ncu-rep',
        sys.executable,plan['worker_script'],'--plan',str(args.plan),'--output',str(args.output)]
    return subprocess.run(command,timeout=150,check=False).returncode


if __name__=='__main__':raise SystemExit(main())
