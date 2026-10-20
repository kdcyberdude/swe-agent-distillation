"""Verify and enumerate all inference payloads from the rejected warmup capture."""
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'
QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    signal.alarm(240)
    archives=[]
    assert read(QUEUE/'adk-e2b-qat-MTP2-hostRAM201-failure-CPU-20261020-v661'/'receipt.json')['exit_code']==0
    for version,label,code in [('650','adk-e2b-qat-MTP2-hostRAM201-closure-CPU-20261020-v650',1),
                               ('660','adk-e2b-qat-MTP2-hostRAM201-closure-CPU-20261020-v660',1),
                               ('661','adk-e2b-qat-MTP2-hostRAM201-failure-CPU-20261020-v661',0)]:
        source=QUEUE/label;receipt=read(source/'receipt.json');manifest=read(source/'job.json')
        assert receipt['exit_code']==code and not receipt['timed_out']
        assert not receipt.get('resource_violation') and not manifest['gpus']
        target=PREP/f'CPU_terminal_v{version}'
        target.mkdir()
        for name in ('job.json','launch.json','receipt.json','log.txt'):
            if (target/name).exists():assert sha(target/name)==sha(source/name)
            else:shutil.copyfile(source/name,target/name)
        folders=['sources','worker']
        if not (source/'worker').exists():
            assert version=='650' and code==1
            assert 'Require an explicitly pinned audit in this QAT cohort' in (source/'log.txt').read_text()
            folders=['sources']
            with (target/'worker_output_absence.json').open('x') as stream:
                stream.write(json.dumps(dict(expected=True,reason='Original entrypoint naming guard rejected before output creation'))+'\n')
        for name in folders:shutil.copytree(source/name,target/name)
        for path,digest in manifest['source_sha256'].items():
            assert sha(Path(path))==sha(target/'sources'/digest)==digest
        archives.append(dict(label=label,exit_code=code,source_pins=len(manifest['source_sha256'])))
    failure=read(PREP/'closed_failure_v651.json')
    assert failure['retention_only'] and not failure['source_snapshot_errors']
    run=Path(failure['run'])
    records=[BASE/'runs_native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'/run.name,Path(failure['record'])]
    indices=[read(record/'episode_evidence_index.json') for record in records]
    assert indices[0]['attempts']==indices[1]['attempts']==failure['retained_attempts']
    snapshots={row['manifest']:row for index in indices for row in index['snapshots']}
    task_ids=read(ROOT/'benchmarks/task_ids.json')
    files=set();checks=total=0
    for relative,row in snapshots.items():
        path=ROOT/relative;manifest=read(path)
        assert manifest['source_directory']==row['source_directory']
        assert manifest['snapshot_sha256']==row['snapshot_sha256']
        hashes={name:item['sha256'] for name,item in manifest['files'].items()}
        assert hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()==manifest['snapshot_sha256']
        if manifest['task_number'] is not None:
            assert task_ids[manifest['task_number']-1]==manifest['instance_id']
        files.add(relative)
        for name,item in manifest['files'].items():
            digest=hashlib.sha256();size=0
            for stored in item['stored_paths']:
                payload=path.parent/stored
                assert payload.is_relative_to(path.parent) and payload.is_file() and not payload.is_symlink()
                with payload.open('rb') as stream:
                    while chunk:=stream.read(2**20):digest.update(chunk);size+=len(chunk)
                files.add(str(payload.relative_to(ROOT)))
            assert digest.hexdigest()==item['sha256'] and size==item['bytes'],(path,name)
            checks+=1;total+=size
    for record in records:
        if (record/'prepared_sources/submission.zip').exists():
            (record/'.gitignore').write_text('# Retain exact frozen actor source archive.\n!prepared_sources/submission.zip\n')
    for directory in (PREP,*records):
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.add(str(Path(__file__).relative_to(ROOT)))
    output=PREP/'complete_evidence_file_manifest_v664.json'
    files.add(str(output.relative_to(ROOT)))
    result=dict(passed=True,retention_only=True,attempts=failure['retained_attempts'],
        snapshots=len(snapshots),payload_checks=checks,payload_bytes=total,
        records=[str(path) for path in records],CPU_archives=archives,files=sorted(files),
        scope='Every completed/partial rejected-RAM201 inference payload and ordered chunk verified by SHA256/length; '
              'original CPU naming failure, strict context/task rejection and independent forensic retention '
              'plus complete sources/logs remain. No repaired work, qualified MFU or quality claim. Raw artifacts stay on Alex.')
    with output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ('files','CPU_archives')},indent=2))
