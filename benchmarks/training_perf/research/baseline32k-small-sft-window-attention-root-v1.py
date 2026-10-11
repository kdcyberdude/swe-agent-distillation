"""Default-off root-only original source/lease ingress for historical local8166."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
worker=__import__('baseline32k-small-sft-window-attention-worker-v1')
original=__import__('baseline32k-large-SFT600-observer-root-v1')


def admit():
    require,read,sha,write=worker.require,worker.read,worker.sha,worker.write
    review_path,manifest_path=(HERE/(worker.PREFIX+n+'-v1.json') for n in ('root-review','manifest'))
    require(all(not p.exists() for p in (worker.AP,review_path,manifest_path)),'Fresh one-time root outputs only')
    plan=read(worker.PREP)
    worker.validate_plan(plan,dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True)))
    for p,digest in plan['source_sha256'].items():require(sha(p)==digest,'Exact held source/metadata identity')
    for p,digest in plan['source_proof'].items():
        proof=read(p)
        require(sha(p)==digest and proof['passed'] and proof['GPU_calls']==0
            and proof['framework_imports']==0,'Earned CPU-only interface/source proof')
    origin=plan['original_capture_provenance'];closed=read(origin['outer_receipt']['path'])
    require(sha(origin['outer_receipt']['path'])==origin['outer_receipt']['sha256']
        and closed['exit_code']==0 and closed['finished_utc'],'Retained actual closed native capture')
    fixture=plan['fixture_manifest']
    require(sha(fixture['path'])==fixture['sha256'] and read(fixture['path'])==plan['fixture_metadata'],
        'Unchanged represented local metadata')
    path=Path(plan['fixture_payload']['path']);expected_stat=plan['fixture_stable_stat'][str(path)]
    require(not path.is_symlink() and worker.stable_stat(path)==expected_stat,'Actual payload stable before root stream')
    digest=hashlib.sha256();count=0
    with path.open('rb') as file:
        for block in iter(lambda:file.read(2**20),b''):count+=len(block);digest.update(block)
    require(count==plan['payload_bytes'] and worker.stable_stat(path)==expected_stat,
        'Actual full represented payload streamed once before admission')
    payload_hash={str(path):digest.hexdigest()}
    native_review=read(original.NATIVE_REVIEW)
    require(sha(original.NATIVE_REVIEW)=='63f47b81c795d14c3365a5cf560721615d5b080c53037b13773e68bfcf856936'
        and native_review['passed'],'Retained original installed native207 endpoint closure')
    additional=dict(native_review['additional_source_sha256'])
    additional.update({p:d for p,d in plan['source_sha256'].items() if Path(p).suffix=='.py'})
    additional.update({str(Path(__file__).resolve()):sha(__file__),
        str(Path(original.__file__).resolve()):sha(original.__file__)})
    site=worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/safetensors'
    additional.update({str(site/n):sha(site/n) for n in ('__init__.py','torch.py')})
    require(all(p not in plan['source_sha256'] or plan['source_sha256'][p]==d for p,d in additional.items()),
        'No conflicting original/native local source pins')
    sources={**plan['source_sha256'],**additional}
    require(all(sha(p)==d for p,d in sources.items()),'Actual unchanged source endpoints')
    sys.path.insert(0,str(HERE.parent))
    from gpu_queue import LAB,DEFAULT_QUEUE,reservation,sample,validate
    with reservation(LAB,list(range(6))) as descriptors:
        require(len(descriptors)==7 and not list((DEFAULT_QUEUE/'ready').glob('*.json')),'Original all6 seven-lease gate')
        owners,queue=sample(LAB),read(DEFAULT_QUEUE/'status.json')
        require(not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
            and not owners['active_lab_jobs'] and set(owners['gpus'])==set(range(6))
            and all(owners['gpus'][i]['uuid']==plan['GPU_UUIDs'][i]
                and all(row['type']=='G' for row in owners['gpus'][i]['owners']) for i in range(6)),
            'Actual owner/lease absence; reserve0-5 and never physical6')
        free=shutil.disk_usage(worker.ROOT).free
        require(free>=8*2**30+worker.EXECUTION['output_reserve_bytes'],'Output bound plus8GiB disk headroom')
        write(review_path,dict(source_review_passed=True,root_authorized_once=True,blockers=[],
            checked_at_UTC=datetime.now(timezone.utc).isoformat(),additional_source_sha256=additional,
            reviewed_source_sha256=sources,current_owner_snapshot=owners,current_queue_snapshot=queue,
            fixture_payload_sha256=payload_hash,fixture_payload_bytes=count,fixture_stable_stat=plan['fixture_stable_stat'],
            fixture_payloads_independently_streamed=True,original_capture_provenance=origin,
            disk_free_bytes=free,checkpoint_loaded=False,
            qualification_scope='Historical8166 local operation only; no current32K training/MFU/quality qualification.'))
        admitted=dict(plan,default_off=False,dispatch_allowed=True,
            root_admission=dict(review=original.link(review_path),attempt_id=uuid.uuid4().hex,admitted=True))
        worker.validate_plan(plan,admitted);worker.native.review_sources(admitted);write(worker.AP,admitted)
        manifest=dict(label=plan['job_label'],command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),
            str(HERE/(worker.PREFIX+'controller-v1.py')),'--run','--output','{output}'],
            gpus=list(range(6)),cpu_threads=4,worker_threads=1,max_ram_gib=4,timeout_seconds=120,
            max_gpu_memory_mib={str(i):8192 if i==2 else 64 for i in range(6)},
            environment=dict(CUBLAS_WORKSPACE_CONFIG=':4096:8'),kind='diagnostic',diagnostic_timing=True,
            root_authorized_once=True,dispatch_allowed=True,source_sha256=worker.queue_sources(admitted),decision=plan['decision'])
        validate(manifest);write(manifest_path,manifest)
        return original.link(manifest_path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={46},'Root-only CPU46 fresh admission')
        print(json.dumps(admit()))
    else:print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"payload_reads":0}')
