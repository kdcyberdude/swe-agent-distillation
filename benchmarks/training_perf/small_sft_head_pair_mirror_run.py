"""Exclusive six-card wrapper for the bounded physical0/2 IPC component."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--dense',type=Path,required=True)
    parser.add_argument('--extension',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=6',
        str(Path(__file__).with_name('small_sft_head_pair_mirror_probe.py')),
        '--capture',str(args.capture),'--dense',str(args.dense),'--extension',str(args.extension),'--output',str(args.output)]
    with (args.output/'workers.log').open('w') as stream:
        child=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=225)
    assert child.returncode==0,(args.output/'workers.log').read_text()[-6000:]
    reports=[json.loads((args.output/f'rank{r}.json').read_text()) for r in (0,2)]
    assert all(row['completed'] for row in reports)
    assert sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())<64*2**20
    (args.output/'result.json').write_text(json.dumps(dict(completed=True,active_ranks=[0,2],
        eligible_for_FP32=all(row['eligible_for_FP32'] for row in reports),
        scope='Component integrity/cost only; full32K FP32 qualification, actual model memory/time/quality/sustainedMFU remain separate.'),indent=2)+'\n')
