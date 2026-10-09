"""Bounded CPU-only preparation/test gate, retaining create-only receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['test','prepare'],required=True);parser.add_argument('--label',required=True)
    args=parser.parse_args();os.sched_setaffinity(0,{28,29})
    directory=HERE/args.label;directory.mkdir();entry=HERE/('test_e2b_native_constructor_v2.py' if args.mode=='test' else 'prepare_e2b_actor_density_v1.py')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    began=time.monotonic();peak=0;failure=None
    with (directory/'stdout.log').open('x') as log:
        process=subprocess.Popen([str(ROOT/'benchmarks/.venv/bin/python'),str(entry)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while process.poll() is None:
            rss=0
            for file in Path('/proc').glob('[0-9]*/stat'):
                try:
                    fields=file.read_text().rsplit(')',1)[1].split()
                    if int(fields[2])==process.pid:rss+=int(fields[21])*os.sysconf('SC_PAGE_SIZE')
                except (FileNotFoundError,ProcessLookupError):pass
            peak=max(peak,rss)
            if rss>2*2**30 or time.monotonic()-began>120:
                failure='CPU RAM/wall limit exceeded';os.killpg(process.pid,signal.SIGKILL);break
            time.sleep(.05)
        code=process.wait()
    pins={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [entry,HERE/'e2b_actor_density_v1.py',Path(__file__)]}
    receipt={'kind':'e2b_actor_density_cpu_gate_v1','mode':args.mode,'exit_code':code,'failure':failure,'wall_seconds':time.monotonic()-began,
        'max_RSS_bytes':peak,'CPU_affinity':[28,29],'CUDA_VISIBLE_DEVICES':'','source_sha256':pins,'full_model_weights_loaded':False}
    with (directory/'receipt.json').open('x') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
    print(json.dumps(receipt));raise SystemExit(code or bool(failure))


if __name__=='__main__':main()
