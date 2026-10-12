"""Root-only admission; retain the original installed endpoints and six leases."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
from types import FunctionType
import uuid

worker=__import__('baseline32k-small-SFT-native-window-pilot-worker-v1')
controller=__import__('baseline32k-small-SFT-native-window-pilot-controller-v1')
original=__import__('baseline32k-small-SFT600-observer-query600-root-v1')
HERE,ROOT=worker.HERE,worker.ROOT
PREFIX='baseline32k-small-SFT-native-window-pilot-'
REVIEW=HERE/(PREFIX+'root-review-v1.json')
MANIFEST=HERE/(PREFIX+'manifest-v1.json')
PROOF=HERE/(PREFIX+'CPUproof-v1.json')
PINS={'PREP-v1.json':'c9082cf865eeb0b194541cc42ad62582a0100dba96af318797ec5ecbebca30dc',
    'CPUproof-v1.json':'e1191b214e7dee4c5e8e01f683a9261ad427a2458200535ec57e8710d6170e07'}
model_witness=FunctionType(original.model_witness.__code__,dict(vars(original),worker=worker),'model_witness')


def admit():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},'Root CPU46 only')
    worker.require(all(not p.exists() for p in (worker.AP,REVIEW,MANIFEST)),'Append-only pilot authority')
    for leaf,digest in PINS.items():worker.require(worker.sha(HERE/(PREFIX+leaf))==digest,'Frozen pilot '+leaf)
    plan=worker.read(worker.PREP);proof=worker.read(PROOF)
    worker.require(proof['passed'] and proof['framework_imports']==proof['GPU_calls']==proof['authority_calls']==0
        and all(worker.sha(p)==d for p,d in proof['source_sha256'].items()),'Actual source-only pilot proof')
    worker.require(plan['operation']==worker.OPERATION and plan['comparison_policy']==controller.POLICY,
        'Predeclared original objective, flags and provisional comparison bounds')
    native_review=worker.read(original.NATIVE_REVIEW)
    worker.require(native_review['passed'],'Original installed native endpoint review')
    additional=dict(native_review['additional_source_sha256'])
    for path in (Path(__file__).resolve(),Path(original.__file__).resolve()):additional[str(path)]=worker.sha(path)
    sources={**plan['source_sha256'],**additional,str(worker.PREP):worker.sha(worker.PREP)}
    worker.require(all(p not in plan['source_sha256'] or plan['source_sha256'][p]==d for p,d in additional.items())
        and all(worker.sha(p)==d for p,d in sources.items()),'Exact original and candidate source closure')
    cost=plan['cost']
    worker.require(cost['worker_seconds']==180 and cost['controller_seconds']==200 and cost['queue_seconds']==210
        and cost['cpu_threads']==24 and cost['host_max_ram_gib']==128
        and cost['allocator_bytes']==native_review['cost']['allocator_bytes']
        and cost['owned_output_max_bytes']==2*2**30 and cost['disk_headroom_bytes']==8*2**30,
        'Bounded180/200/210s,24CPU128GiB; original allocator,2GiB output and8GiB headroom')
    model=model_witness(dict(plan,actual_native600=worker.read(original.worker.PREP)['actual_native600']))
    for name in ('state','gradient'):
        worker.require(controller.stat(plan['baseline'][name+'_path'])==plan['baseline'][name+'_stat'],'Stable paid native '+name)
    sys.path.insert(0,str(HERE.parent))
    from gpu_queue import LAB,DEFAULT_QUEUE,reservation,sample,validate
    with reservation(LAB,list(range(6))) as descriptors:
        owners,queue=sample(LAB),worker.read(DEFAULT_QUEUE/'status.json')
        worker.require(len(descriptors)==7 and not owners['active_lab_jobs'] and not queue['paused']
            and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
            and not list((DEFAULT_QUEUE/'ready').glob('*.json')),'Fresh seven leases and empty queue')
        worker.require(set(owners['gpus'])==set(range(6)) and all(owners['gpus'][i]['uuid']==plan['GPU_UUIDs'][i]
            and all(p['type']=='G' for p in owners['gpus'][i]['owners']) for i in range(6)),
            'Original physical0–5 identities and no compute owners; GPU6 excluded')
        free=shutil.disk_usage(ROOT).free
        worker.require(free>=cost['owned_output_max_bytes']+cost['disk_headroom_bytes'],'Original output reserve and8GiB headroom')
        worker.write(REVIEW,dict(source_review_passed=True,checked_at_UTC=datetime.now(timezone.utc).isoformat(),
            additional_source_sha256=additional,reviewed_source_sha256=sources,
            root_checked_metadata_sha256={str(original.NATIVE_REVIEW):worker.sha(original.NATIVE_REVIEW),str(PROOF):worker.sha(PROOF)},
            current_owner_snapshot=owners,current_queue_snapshot=queue,model_identity=model,actual_disk_free_bytes=free,
            resource_limit=cost,decision=plan['decision'],numerical_qualified=False,training_quality_qualified=False,
            profiled_native_timing_not_comparable=True,absolute_attention_FP32_policy_held=True))
        admitted=dict(plan,default_off=False,dispatch_allowed=True,
            root_admission=dict(review=dict(path=str(REVIEW),sha256=worker.sha(REVIEW)),attempt_id=uuid.uuid4().hex,admitted=True))
        worker.guard.review_sources(admitted);worker.write(worker.AP,admitted);worker.admission(worker.AP)
        job=dict(label=plan['job_label'],command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(controller.__file__).resolve()),
            '--run','--output','{output}'],gpus=list(range(6)),cpu_threads=24,worker_threads=4,max_ram_gib=128,
            timeout_seconds=210,max_gpu_memory_mib={str(i):31744 if i in (0,1,5) else 24064 for i in range(6)},
            environment={'PYTORCH_ALLOC_CONF':'expandable_segments:True'},kind='diagnostic',diagnostic_timing=True,
            decision=plan['decision'],source_sha256=worker.queue_sources(admitted))
        validate(job);worker.write(MANIFEST,job)
        return dict(manifest=str(MANIFEST),sha256=worker.sha(MANIFEST),enqueued=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:print(worker.old.json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0}')
