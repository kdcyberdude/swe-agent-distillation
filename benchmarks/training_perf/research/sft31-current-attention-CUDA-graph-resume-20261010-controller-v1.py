"""Default-off root-only manifest constructor; no framework or queue mutation."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-attention-CUDA-graph-resume-20261010-'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def manifest(plan_path):
    plan=json.loads(plan_path.read_text());card=plan['GPU']['index']
    if card not in (0,3) or plan_path.resolve()!=HERE/(PREFIX+f'admitted-gpu{card}-v1.json'):
        raise ValueError('Private admitted graph AP only')
    if plan['default_off'] or not plan['dispatch_allowed']:
        raise ValueError('Root admission required before manifest')
    sources=dict(plan['source_sha256'])
    prep_path=HERE/(PREFIX+f'prepare-gpu{card}-v1.json')
    sources.update({str(prep_path):sha(prep_path),str(plan_path):sha(plan_path),
        plan['root_source_admission']['path']:plan['root_source_admission']['sha256']})
    return dict(label=plan['job_label'],kind='diagnostic',diagnostic_timing=True,gpus=[card],
        cpu_threads=1,worker_threads=1,max_ram_gib=4,timeout_seconds=75,
        max_gpu_memory_mib={str(card):5120},max_artifact_bytes=64*2**20,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'worker-v1.py')),
            '--run','--plan',str(plan_path),'--output','{output}'],
        environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1',
            'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'},
        source_sha256=sources)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--emit',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.emit:
        print('{"default_off":true,"queue_mutations":0}')
    else:
        if not args.plan or not args.output or args.output.exists():
            raise ValueError('Explicit fresh root manifest output required')
        args.output.write_text(json.dumps(manifest(args.plan),indent=2)+'\n')
