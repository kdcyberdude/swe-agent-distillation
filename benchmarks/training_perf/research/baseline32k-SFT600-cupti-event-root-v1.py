"""Default-off root-only original queue/reservation admission for event clocks."""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import uuid

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-SFT600-cupti-event-'
REVIEW=HERE/(PREFIX+'root-review-v1.json')
MANIFEST=HERE/(PREFIX+'manifest-v1.json')
PROOF=HERE/(PREFIX+'CPUproof-v1.json')
spec=importlib.util.spec_from_file_location('root_event_clock_worker',HERE/(PREFIX+'probe-worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def manifest(plan):
    return dict(label=plan['job_label'],command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),
        str(HERE/(PREFIX+'probe-controller-v1.py')),'--run','--output','{output}'],
        gpus=list(range(6)),cpu_threads=8,worker_threads=1,max_ram_gib=8,timeout_seconds=45,
        max_gpu_memory_mib={str(i):256 for i in range(6)},environment={},kind='diagnostic',
        diagnostic_timing=True,root_authorized_once=True,dispatch_allowed=True,
        decision='Resolve local CUPTI Event2 timestamp normalization on all3SM89/all3SM120 devices with192 event-only host witnesses; no model/kernels/PM/full600 qualification.')


def current_gate(plan,owners,queue,disk_free):
    worker.require(plan['operation']==worker.OPERATION and plan['cost']==worker.COST
        and plan['timeout_seconds']==45,'Exact bounded event witness contract')
    worker.require(not owners['active_lab_jobs'] and set(owners['gpus'])==set(range(6))
        and all(owners['gpus'][i]['uuid']==plan['GPU_UUIDs'][i]
            and all(row['type']=='G' for row in owners['gpus'][i]['owners']) for i in range(6)),
        'Original current all6 compute/lab owner absence')
    worker.require(not queue['running'] and not queue['pending'] and not queue['orphaned_jobs'],
        'Original all6 queue absence')
    worker.require(disk_free>=8*2**30+plan['cost']['output_reserve_bytes'],'Bounded16MiB output plus8GiB headroom')


def admit():
    worker.require(all(not p.exists() for p in (worker.AP,REVIEW,MANIFEST)),'New append-only root outputs')
    plan,proof=worker.read(worker.PREP),worker.read(PROOF)
    worker.require(proof['passed'] is True and proof['GPU_calls']==proof['CUPTI_API_calls']==0
        and proof['authority_or_dispatch_calls']==0 and proof['PREP_sha256']==worker.sha(worker.PREP),
        'Exact retained no-GPU/no-authority source proof')
    sources=dict(plan['source_sha256'])
    worker.require(proof['source_sha256']==sources and sources[str(Path(__file__).resolve())]==worker.sha(__file__),
        'Exact source/binary producer/helper/proof/root closure')
    for name,digest in {**sources,**plan['local_API_sha256']}.items():
        worker.require(worker.sha(name)==digest,'Source/API/library closure changed: '+name)
    sys.path.insert(0,str(HERE.parent))
    from gpu_queue import LAB,DEFAULT_QUEUE,reservation,sample,validate
    with reservation(LAB,list(range(6))) as descriptors:
        worker.require(len(descriptors)==7,'Original shared lab+six sorted UUID exclusive absence gate')
        owners,queue=sample(LAB),worker.read(DEFAULT_QUEUE/'status.json')
        worker.require(not list((DEFAULT_QUEUE/'ready').glob('*.json')),'No pending ready queue experiments')
        current_gate(plan,owners,queue,shutil.disk_usage(worker.ROOT).free)
        additional={str(HERE/(PREFIX+name)):worker.sha(HERE/(PREFIX+name))
            for name in ('probe-worker-v1.py','probe-controller-v1.py','root-v1.py','CPUproof-v1.py')}
        worker.write(REVIEW,dict(schema='baseline32k_CUPTI_event_clock_root_review_v1',
            source_review_passed=True,root_authorized_once=True,blockers=[],
            checked_at_UTC=datetime.now(timezone.utc).isoformat(),additional_source_sha256=additional,
            reviewed_source_sha256=sources,local_API_sha256=plan['local_API_sha256'],
            source_only_CPUproof=dict(path=str(PROOF),sha256=worker.sha(PROOF)),
            current_owner_snapshot=owners,current_queue_snapshot=queue,
            lease_absence='Original gpu_queue.reservation labSH + sixUUID EX; no alternative authority',
            clock_normalization_qualified=False,full600_qualified=False,observer_overhead_qualified=False))
        admitted=dict(plan,default_off=False,dispatch_allowed=True,root_admission=dict(
            review=dict(path=str(REVIEW),sha256=worker.sha(REVIEW)),attempt_id=uuid.uuid4().hex,admitted=True))
        worker.validate_plan(plan,admitted);worker.native.review_sources(admitted)
        worker.write(worker.AP,admitted)
        job=manifest(admitted);job['source_sha256']=worker.queue_sources(admitted);validate(job)
        worker.write(MANIFEST,job)
        return dict(path=str(MANIFEST),sha256=worker.sha(MANIFEST))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    args=parser.parse_args()
    if not args.admit:
        print('{"default_off":true,"authority_calls":0,"GPU_calls":0}');return
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},
        'Root-only CPU46 fresh existing admission; source agent never mints')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(120)
    print(json.dumps(admit()))


if __name__=='__main__':main()
