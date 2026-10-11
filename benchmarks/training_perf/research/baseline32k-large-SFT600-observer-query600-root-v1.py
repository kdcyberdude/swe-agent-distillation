"""Default-off original all6 reservation admission for one held native600 run."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import sys
import uuid
old=__import__('baseline32k-large-SFT600-observer-root-v1')
worker=__import__('baseline32k-large-SFT600-observer-query600-worker-v1')
HERE,ROOT=worker.HERE,worker.ROOT;PREFIX='baseline32k-large-SFT600-observer-query600-'
REVIEW=HERE/(PREFIX+'root-review-v1.json');MANIFEST=HERE/(PREFIX+'manifest-v1.json')
PROOF=HERE/(PREFIX+'CPUproof-v1.json')
require,read,sha=worker.require,worker.read,worker.sha
link=old.link
scope=dict(old.validate_current.__globals__,worker=worker)
source=worker.observer.private(old.validate_current,None,
    [("== 580","== 1240",1),("== 590","== 1280",1),("== 600","== 1300",1)],globals_override=scope)
validate_current=source


def manifest(plan):
    value=old.manifest(plan)
    value.update(label=plan['job_label'],command=[str(ROOT/'benchmarks/.venv/bin/python'),
        str(HERE/(PREFIX+'controller-v1.py')),'--run','--output','{output}'],timeout_seconds=1300,
        decision=plan['budget_basis']['decision'])
    return value


def admit():
    require(all(not p.exists() for p in (worker.AP,REVIEW,MANIFEST)),'New append-only actual admission outputs')
    plan=read(worker.PREP);worker.validate_plan(plan,dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True)))
    proof=read(PROOF)
    require(proof['passed'] and proof['GPU_calls']==0 and proof['framework_imports']==0
        and proof['AP_or_dispatch'] is False and sha(PROOF)==plan['source_only_query_proof']['sha256'],
        'Actual frozen source-only query600 proof')
    require(all(sha(p)==d for p,d in proof['source_sha256'].items())
        and proof['source_sha256'][str(Path(__file__).resolve())]==sha(__file__),'Exact executable/helper/proof source pins')
    for field in ('actual_short_operation_clock_probe','actual_native_observer_capacity'):
        witness=plan[field];require(sha(witness['path'])==witness['sha256'] and read(witness['path'])['passed'],
            'Actual unchanged prerequisite screen; scope remains limited')
    native_review,full=read(old.NATIVE_REVIEW),read(old.FULL_PROOF)
    require(native_review['passed'] and sha(old.NATIVE_REVIEW)=='63f47b81c795d14c3365a5cf560721615d5b080c53037b13773e68bfcf856936'
        and sha(old.FULL_PROOF)=='83e5edcbd40cf4763caf944f3317d8ed86801c69c7c2b02ae4184bc96c8846e5','Retained native source and full checkpoint proof')
    additional=dict(native_review['additional_source_sha256'])
    additional.update({str(old.NATIVE_REVIEW):sha(old.NATIVE_REVIEW),str(old.FULL_PROOF):sha(old.FULL_PROOF)})
    require(all(p not in plan['source_sha256'] or plan['source_sha256'][p]==d for p,d in additional.items()),'Installed/source endpoint agreement')
    sources={**plan['source_sha256'],**additional,str(worker.PREP):sha(worker.PREP)}
    require(all(sha(p)==d for p,d in sources.items()),'Actual unchanged complete source closure')
    sys.path.insert(0,str(HERE.parent))
    from gpu_queue import LAB,DEFAULT_QUEUE,reservation,sample,validate
    with reservation(LAB,list(range(6))) as descriptors:
        require(len(descriptors)==7 and not list((DEFAULT_QUEUE/'ready').glob('*.json')),'Original all6 lease/ready absence gate')
        owners,queue=sample(LAB),read(DEFAULT_QUEUE/'status.json')
        require(not queue['paused'],'Current queue dispatch active')
        st=Path(full['model_path']).stat()
        stat=dict(device=st.st_dev,inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns)
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();free=shutil.disk_usage(ROOT).free
        validate_current(plan,owners,queue,full,stat,boot,free)
        worker.write(REVIEW,dict(source_review_passed=True,root_authorized_once=True,blockers=[],
            checked_at_UTC=datetime.now(timezone.utc).isoformat(),boot_id=boot,additional_source_sha256=additional,
            reviewed_source_sha256=sources,current_owner_snapshot=owners,current_queue_snapshot=queue,
            actual_model_content=link(old.FULL_PROOF),source_only_CPU_proof=link(PROOF),actual_disk_free_bytes=free,
            resource_limit=plan['budget_basis'],observer_stage=worker.STAGE,numerical_qualified=False,
            performance_overhead_qualified=False,ten_minute_qualified=False))
        admitted=dict(plan,default_off=False,dispatch_allowed=True,
            root_admission=dict(review=link(REVIEW),attempt_id=uuid.uuid4().hex,admitted=True))
        worker.validate_plan(plan,admitted);worker.native.review_sources(admitted);worker.write(worker.AP,admitted)
        job=manifest(admitted);job['source_sha256']=worker.queue_sources(admitted);validate(job)
        worker.write(MANIFEST,job);return link(MANIFEST)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},'Root-only fresh CPU46 admission')
        print(worker.native.json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"framework_imports":0}')
