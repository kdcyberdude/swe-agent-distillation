"""Bounded common-native held-out NLL with immutable matched17 endpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=Path('/alex/gemma_swe_artifacts/small_sft50_20261015')
LINK=ROOT/'benchmarks/results/training_perf/small_sft50_20261015'
JOBS=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())


def prepare(seed,candidate,training,label):
    job=JOBS/training;receipt=read(job/'receipt.json')
    assert receipt['exit_code']==0 and not receipt['timed_out']
    candidate=candidate.resolve()
    if candidate.is_relative_to(ART):candidate_pin=LINK/candidate.relative_to(ART)
    else:
        assert candidate.is_relative_to(JOBS.resolve())
        candidate_pin=JOBS/candidate.relative_to(JOBS.resolve())
    control_label=('small-sft15-cache16-control17-20261013-v3' if seed==7 else 'small-sft15-seed11-control17-20261013-v1')
    control=ART.parent/'small_sft15_20261013'/control_label
    alias=ART/f'control-seed{seed}'
    if not alias.exists():alias.symlink_to(control,target_is_directory=True)
    assert alias.resolve()==control.resolve()
    template=ART.parent/f'small_sft30_20261013/small-sft30-BMM-seed{seed}-quality17-20261013-v1.json'
    j=read(template)
    paths={Path(p) for p in j['source_sha256'] if 'small_sft30_seed' not in p}
    paths|={Path(__file__),candidate_pin,candidate_pin.with_suffix('.json'),
        LINK/f'control-seed{seed}/rank2.training-state.safetensors',LINK/f'control-seed{seed}/rank2.training-state.json',
        LINK/f'control-seed{seed}/result.json',job/'receipt.json',job/'job.json'}
    j['label']=label
    j['command'][j['command'].index('--candidate')+1]=str(candidate)
    j['command'][j['command'].index('--candidate-job')+1]=training
    j['source_sha256']={str(p):sha(p) for p in paths}
    j['decision']='Best small-SFT candidate: unchanged original-HF-SDPA scorer, exact44 external held-out examples/23repositories, same BF16 checkpoint/rank32/response masks; candidate/native matched at17 real Adam updates and initialization seed'+str(seed)+'. Reuse native17 control; unchanged prospective0.01nats/token one-sided repository-bootstrap noninferiority margin. CPU/operation gates and unprofiled training screens cannot establish quality.180worker/200queue,2CPU/16GiBRAM/18GiBVRAM/5MiBoutput; no protected129 outcomes, convergence or wholejob-to-equivalent-quality claim.'
    sys.path.insert(0,str(HERE.parent));import gpu_queue
    gpu_queue.validate(j)
    path=ART/(label+'.json')
    with path.open('x') as stream:json.dump(j,stream,indent=2);stream.write('\n')
    return path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(7,11),required=True)
    p.add_argument('--candidate',type=Path,required=True);p.add_argument('--training-job',required=True);p.add_argument('--label',required=True)
    a=p.parse_args();print(prepare(a.seed,a.candidate,a.training_job,a.label))
