"""Root-only fresh all-six admission of one sparse retained norm endpoint."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import sys
import uuid

worker=__import__('baseline32k-large-grpo-layer0-norm-endpoint-worker-v1')
HERE,ROOT,PREFIX=worker.HERE,worker.ROOT,worker.PREFIX
REVIEW=HERE/(PREFIX+'root-review-v1.json');MANIFEST=HERE/(PREFIX+'manifest-v1.json')
def manifest(plan,sources):
    return dict(label=plan['job_label'],gpus=list(range(6)),cpu_threads=4,max_ram_gib=4,timeout_seconds=45,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),'--run','--output','{output}'],
        max_gpu_memory_mib={str(i):2048 if i==1 else 256 for i in range(6)},environment={},kind='diagnostic',
        decision=plan['decision'],source_sha256=sources)
def admit():
    worker.require(all(not path.exists() for path in (worker.AP,REVIEW,MANIFEST)),'New original root admission only')
    plan=worker.read(worker.PREP);proof=worker.read(HERE/(PREFIX+'CPUproof-v1.json'))
    worker.require(proof['passed'] and proof['GPU_calls']==0 and proof['CUDA_initialized'] is False
        and proof['authority_calls']==0,'Actual endpoint CPU codec/controller prefix proof, no hardware authority')
    sources=dict(plan['source_sha256']);sources[str(worker.PREP)]=worker.sha(worker.PREP)
    worker.require(all(worker.sha(path)==digest for path,digest in sources.items()),'Exact tiny fixture/executable source closure')
    sys.path.insert(0,str(HERE.parent))
    from gpu_queue import LAB,DEFAULT_QUEUE,reservation,sample,validate
    with reservation(LAB,list(range(6))) as descriptors:
        owners,queue=sample(LAB),worker.read(DEFAULT_QUEUE/'status.json')
        worker.require(len(descriptors)==7 and not queue['paused'] and not list((DEFAULT_QUEUE/'ready').glob('*.json')),
            'Fresh allsix leases/active empty queue; owned GPU use never inferred from utilization')
        worker.require(not owners['active_lab_jobs'],'No active registered laboratory job')
        for index in range(6):
            worker.require(not [owner for owner in owners['gpus'][index]['owners'] if owner['type']!='G'],'No competing compute owners')
        additional={str(Path(__file__).resolve()):worker.sha(__file__)}
        worker.write(REVIEW,dict(checked_at_UTC=datetime.now(timezone.utc).isoformat(),source_review_passed=True,
            additional_source_sha256=additional,reviewed_source_sha256=sources,current_owner_snapshot=owners,
            current_queue_snapshot=queue,source_only_CPU_proof=dict(path=str(HERE/(PREFIX+'CPUproof-v1.json')),sha256=worker.sha(HERE/(PREFIX+'CPUproof-v1.json'))),
            numerical_qualified=False,wholemodel_q_cause_proved=False))
        admitted=dict(plan,default_off=False,dispatch_allowed=True,
            root_admission=dict(review=dict(path=str(REVIEW),sha256=worker.sha(REVIEW)),attempt_id=uuid.uuid4().hex,admitted=True))
        worker.validate_plan(plan,admitted);worker.write(worker.AP,admitted)
        job=manifest(plan,worker.queue_sources(admitted))
        validate(job);worker.write(MANIFEST,job);return dict(path=str(MANIFEST),sha256=worker.sha(MANIFEST))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},'Root CPU46 admission only')
        print(worker.native.json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0}')
