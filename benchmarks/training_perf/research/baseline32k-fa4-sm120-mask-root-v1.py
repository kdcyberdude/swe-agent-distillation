"""Root-only fresh admission for the bounded retained-input explicit-mask diagnostic."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid
from datetime import datetime,timezone

worker=__import__('baseline32k-fa4-sm120-mask-worker-v1')
sys.path.insert(0,str(worker.HERE.parent))
from gpu_queue import LAB,sample


def admit():
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    began=time.monotonic();w=worker
    assert w.sha(w.PREP)=='e112914221f260e845726747ac39678f8b5a5b121ddd86936f9935bdaaf14983'
    prep=w.read(w.PREP)
    old=w.read(w.HERE/'baseline32k-small-sft-fa4-local32k-root-review-v1.json')
    additional=dict(old['additional_source_sha256'])
    additional[str(Path(__file__).resolve())]=w.sha(Path(__file__))
    sources={**prep['source_sha256'],**additional};readbytes=0
    for name,digest in sources.items():
        raw=Path(name).read_bytes();readbytes+=len(raw)
        assert hashlib.sha256(raw).hexdigest()==digest,'Source changed: '+name
    for name,digest in prep['source_proof'].items():assert w.sha(Path(name))==digest
    proof_path=w.HERE/(w.PREFIX+'CPUproof-v1.json');proof=w.read(proof_path)
    assert proof['status']=='PASS' and prep['cost']['compiler_cache_bytes']==2*2**30
    assert proof['generated_source_inversion_exact'] and proof['all_three_mask_branches_private_explicit']
    assert proof['original_FW64_BW32_Atom2_and_gates_unchanged'] and proof['original_global_pointers_preserved']
    assert all(row['new_explicit_mask_mismatches']==0 for row in proof['layouts'])
    assert proof['GPU_work'] is False and proof['framework_imports'] is False and proof['payload_reads']==0
    payload=prep['fixture_payload']['path']
    assert w.stable_stat(Path(payload))==old['fixture_stable_stat'][payload]
    assert prep['represented_payload_sha256']==old['fixture_payload_sha256'][payload]
    queue=w.read(w.ROOT/'benchmarks/results/training_perf/gpu_queue/status.json')
    assert not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
    owners=sample(LAB)
    assert not owners['active_lab_jobs'] and all(x['type']=='G' for g in owners['gpus'].values() for x in g['owners'])
    files=[];leases=[]
    try:
        for path in [LAB/'lease.lock',*sorted((LAB/'gpu-leases').glob('*.lock'))]:
            stream=path.open('r');files.append(stream);fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB);leases.append(str(path))
    finally:
        for stream in reversed(files):stream.close()
    assert len(leases)==7, 'All seven lab/card locks required'
    free=shutil.disk_usage(w.ROOT).free
    required=sum(prep['cost'][key] for key in ('compiler_cache_bytes','output_bytes','disk_headroom_bytes'))
    assert free>=required
    available=int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:')))*1024
    assert available>16*2**30
    review=copy.deepcopy(old)
    review.update(checked_at_UTC=datetime.now(timezone.utc).isoformat(),additional_source_sha256=additional,
        checked_source_pins=len(sources),checked_bytes=readbytes,CPU_seconds=time.monotonic()-began,
        free_disk_bytes=free,host_available_RAM_bytes=available,queue_snapshot=queue,
        fresh_owner_snapshot=owners,fresh_all7_locks_available=leases,
        current_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        decision=prep['decision'],limits=prep['cost'],
        source_review='Independently reviewed private explicit-coordinate mask and exhaustive retained CPU layout proof; original padding, operands, FP32 reference, VJP policy/hooks and2GiB cache cap preserved. Actual private branch, accuracy, training and performance remain pending.',
        new_cache_and_route_proof=dict(path=str(proof_path),sha256=w.sha(proof_path)))
    review_path=w.HERE/(w.PREFIX+'root-admission-review-v1.json');w.write(review_path,review)
    plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True,
        root_admission=dict(review=dict(path=str(review_path),sha256=w.sha(review_path)),attempt_id=uuid.uuid4().hex,admitted=True))
    assert w.validate_plan(prep,plan) is plan;w.write(w.AP,plan);assert w.admission(w.AP)==plan
    manifest=dict(label=plan['job_label'],kind='diagnostic',
        command=[str(w.ROOT/'benchmarks/.venv/bin/python'),str(w.HERE/(w.PREFIX+'controller-v1.py')),'--run','--output','{output}'],
        gpus=list(range(6)),cpu_threads=4,worker_threads=1,max_ram_gib=8,timeout_seconds=120,
        decision=plan['decision'],source_sha256=w.queue_sources(plan),
        max_gpu_memory_mib={str(i):8192 if i==0 else 512 for i in range(6)})
    path=w.HERE/(w.PREFIX+'manifest-v1.json');w.write(path,manifest)
    return dict(admitted=True,manifest=str(path),source_pins=len(manifest['source_sha256']),
        seconds=time.monotonic()-began,free_disk_bytes=free,required_disk_bytes=required,GPU_calls=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true')
    print(json.dumps(admit() if parser.parse_args().admit else dict(default_off=True,GPU_calls=0)))
