"""Fresh root admission for the native M2 batch profile; no automatic dispatch."""
import argparse
import copy
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import sys
import time

ROOT=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
P='baseline32k-vllm-head-gap-';OUTPUT=P+'root-v3-'
IDENTITY='RESUMHEADPP1HEAD14C';PORT=18825
SOURCE=H/'baseline32k-vllm-head-gap-root-proposals-v3.py'
SOURCE_SHA='9089b6ada10eeb0a243a1867959349834caa1f06818b58034b4ef58cb1a8b25f'
PREP=H/(P+'manifest-PREP-v3.json')
PREP_SHA='c606e68ca9d9c5a3e006524feabe1926c2edba536442098e7cadf396eb2388f6'


def ref(path):
    path=Path(path);raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def create(path,value,mode=0o444):
    raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    assert len(raw)<=2**21
    with Path(path).open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    Path(path).chmod(mode)
    return ref(path)


def load(path):
    spec=importlib.util.spec_from_file_location('_root_profile_'+path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def admit():
    assert os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    assert ref(SOURCE)['sha256']==SOURCE_SHA and ref(PREP)['sha256']==PREP_SHA
    source=load(SOURCE);source.P=P
    assert source._inverse==source._original and source._inverse3==source._v2_compiled and source._head_inverse==source._head_proposal_before and source._guard_inverse2==source._guard_before2 and source._guard_inverse3==source._guard_before3
    propose=source.propose
    inputs=dict(schema='grpo31_profile_root_proposal_inputs_v1',manifest_id=IDENTITY,port=PORT,
        child_CPU_affinity=[0,1],parent_CPU_affinity=2,isolated_queue_GPU_indices=list(range(6)),
        root_authority_output_prefix=str(H/OUTPUT),existing_root_refs={})
    initial=propose(inputs);held=json.loads(PREP.read_text());began=time.monotonic();total=0
    pins={**initial['proposals']['review']['reviewed_source_sha256'],**held['source_sha256']}
    for path in (Path(__file__).resolve(),SOURCE,PREP):pins[str(path.relative_to(ROOT))]=ref(path)['sha256']
    for name,digest in pins.items():
        path=ROOT/name;raw=path.read_bytes();total+=len(raw)
        assert total<=64*2**20 and hashlib.sha256(raw).hexdigest()==digest,name
    proof=source.checked(held['source_proof'])
    assert proof['status']=='PASS' and proof['no_framework_imports'] and proof['no_actor_or_GPU_execution']
    controller=load(Path(held['controller']['path']));parent=load(Path(held['parent_preparation']['path']).with_name(P+'parent-v3.py'))
    controller.private_run_tree(parent._compiled.encode())
    assert parent.BOOT==Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'Declared admitted epoch must match live host'
    sys.path[:0]=[str(H),str(H.parent)];from gpu_queue import LAB,sample
    owners=sample(LAB);queue=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/status.json').read_text())
    assert not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
    assert not owners['active_lab_jobs'] and all(x['type']=='G' for g in owners['gpus'].values() for x in g['owners'])
    files=[];leases=[]
    try:
        for path in [LAB/'lease.lock',*sorted((LAB/'gpu-leases').glob('*.lock'))]:
            stream=path.open('r');files.append(stream);fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB);leases.append(str(path))
    finally:
        for stream in reversed(files):stream.close()
    assert len(leases)==7, 'All lab/card locks required'
    with socket.socket() as sock:sock.bind(('127.0.0.1',PORT))
    free=shutil.disk_usage(ROOT).free;assert free>=9*2**30
    memory=int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:')))*1024
    assert memory>=50*2**30
    reviewed=initial['proposals']['review'];reviewed.update(schema='baseline32k_vllm_batch_actual_root_source_review_v1',
        source_review_passed=True,blockers=[],reviewed_source_sha256=pins,source_bytes=total,
        reviewed_utc=datetime.now(timezone.utc).isoformat(),review_seconds=time.monotonic()-began,
        exact_original_parent_queue_inverse=True,current_owners=owners,queue_snapshot=queue,
        lease_locks_available_during_CPU_admission=leases,disk_free_bytes=free,host_RAM_available_bytes=memory,
        actual_GPU_execution_reviewed=False,strict_model_quality_or_performance_qualified=False,
        current_stat_checks=initial['current_stat_checks'])
    refs=inputs['existing_root_refs'];refs['review']=create(initial['target_refs']['review']['path'],reviewed)
    proposals=propose(inputs)['proposals']
    lifecycle=proposals['lifecycle'];lifecycle.update(root_authorized_once=True,source_review_passed=True,root_lifecycle_admitted=True)
    refs['lifecycle']=create(initial['target_refs']['lifecycle']['path'],lifecycle)
    availability=proposals['availability'];availability.update(root_authorized_once=True,
        exclusive_GPU0_queue_reservation_held_until_terminal=True,readiness='Fresh owner/port/disk/RAM/all7lock checks PASS; controller must inherit actual all6 reservation before startup.',
        live_owner_and_queue_evidence=queue,observed_GPU_owners=owners,issued_utc=datetime.now(timezone.utc).isoformat())
    refs['availability']=create(initial['target_refs']['availability']['path'],availability)
    proposals=propose(inputs)['proposals'];startup=proposals['startup']
    startup.update(root_authorized_once=True,root_lifecycle_admitted=True)
    refs['startup']=create(initial['target_refs']['startup']['path'],startup)
    proposals=propose(inputs)['proposals'];runtime=proposals['runtime']
    runtime.update(root_authorized_once=True,source_review_passed=True)
    refs['runtime']=create(initial['target_refs']['runtime']['path'],runtime)
    helper=load(Path(held['helper']['path']));manifest_path=Path(initial['target_refs']['manifest']['path'])
    manifest=helper.build_current_manifest(refs['startup'],refs['runtime'],IDENTITY,PORT,manifest_path)
    manifest=helper.current().current_source_union(manifest,pins)
    manifest_path.parent.mkdir(mode=0o700);refs['manifest']=create(manifest_path,manifest,0o600)
    final=propose(inputs);permit=final['proposals']['parent']
    permit.update(root_authorized_once=True,source_review_passed=True,
        exclusive_GPU0_queue_reservation_held_until_terminal=True,queue_lab_EX_handoff_admitted=True)
    refs['parent']=create(initial['target_refs']['parent']['path'],permit)
    final=propose(inputs)
    sources={str(ROOT/name):digest for name,digest in pins.items()}
    sources.update({row['path']:row['sha256'] for row in refs.values()})
    queued=dict(label='baseline32k-large-vllm-native-M2-head-gap-v3',kind='diagnostic',
        command=['/usr/bin/python3',held['controller']['path'],'--execute','--permit',refs['parent']['path'],'--permit-sha',refs['parent']['sha256']],
        gpus=list(range(6)),cpu_threads=3,worker_threads=1,max_ram_gib=50,timeout_seconds=340,
        max_gpu_memory_mib={str(i):30000 if i==0 else 512 for i in range(6)},source_sha256=sources,
        decision='Attribute original native M2 decode gaps with passive model/head/actual-sampler stream events and nested current-density/raw-row-copy/hash/fsync wall intervals, at most32 decoded batches/64 actualrows/192 events/30s; original sampling/q/copies/sync/durableack/KV/prompts unchanged. Diagnostic-only; no speedup or whole-GRPO promotion.')
    queue_ref=create(H/(OUTPUT+'queue-manifest.json'),queued)
    return dict(passed=True,queue_manifest=queue_ref,manifest=refs['manifest'],permit=refs['parent'],
        source_pins=len(sources),source_bytes=total,current_stat_checks=initial['current_stat_checks'],GPU_launches=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--admit',action='store_true')
    print(json.dumps(admit() if parser.parse_args().admit else dict(default_off=True,GPU_launches=0)))
