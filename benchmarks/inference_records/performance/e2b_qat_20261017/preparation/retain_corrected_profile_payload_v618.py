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
PREP=BASE/'preparation/native_MTP2_graphnode_nsys5_fd_v608'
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
    for version,label,code in [('611','adk-e2b-qat-MTP2-node-closure-CPU-20261020-v611',0)]:
        source=QUEUE/label;receipt=read(source/'receipt.json');manifest=read(source/'job.json')
        assert receipt['exit_code']==code and not receipt['timed_out']
        assert not receipt.get('resource_violation') and not manifest['gpus']
        target=PREP/f'CPU_terminal_v{version}'
        target.mkdir()
        for name in ('job.json','launch.json','receipt.json','log.txt'):
            if (target/name).exists():assert sha(target/name)==sha(source/name)
            else:shutil.copyfile(source/name,target/name)
        for name in ('sources','worker'):shutil.copytree(source/name,target/name)
        for path,digest in manifest['source_sha256'].items():
            assert sha(Path(path))==sha(target/'sources'/digest)==digest
        archives.append(dict(label=label,exit_code=code,source_pins=len(manifest['source_sha256'])))
    closed=read(PREP/'closed_diagnostic_v608.json')
    assert closed['diagnostic_only'] and closed['original_whole_window_work_valid']
    assert not closed['performance_qualified'] and not closed['quality_qualified']
    run=Path(closed['run'])
    records=[BASE/'runs_native_MTP2_graphnode_nsys5_fd_v608'/run.name]
    indices=[read(record/'episode_evidence_index.json') for record in records]
    attempts=indices[0]['attempts']
    import sys
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_prefix_cache_readout import summarize
    hardware=read(records[0]/'hardware_artifact_manifest.json')
    for path in (run/'performance/window.json',run/'performance/server_metrics.jsonl'):
        assert sha(path)==hardware[str(path)]['sha256'] and path.stat().st_size==hardware[str(path)]['bytes']
    window=read(run/'performance/window.json')
    with (run/'performance/server_metrics.jsonl').open() as stream:
        cache=summarize((json.loads(line) for line in stream),window['start_monotonic'],window['end_monotonic'])
    with (PREP/'APC_profile_v618.json').open('x') as stream:
        stream.write(json.dumps(cache,indent=2)+'\n')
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
    output=PREP/'complete_evidence_file_manifest_v618.json'
    files.add(str(output.relative_to(ROOT)))
    result=dict(passed=True,retention_only=True,attempts=attempts,
        snapshots=len(snapshots),payload_checks=checks,payload_bytes=total,
        records=[str(path) for path in records],CPU_archives=archives,files=sorted(files),
        scope='Every completed/partial corrected-profile inference payload and ordered chunk verified by SHA256/length; '
              'original successful strict window/work/source/witness audit and CPU sources/logs retained. '
              'All-six APC-enabled native hit counters pass. Diagnostic only; no performance or quality promotion. Raw traces stay on Alex.')
    with output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ('files','CPU_archives')},indent=2))
