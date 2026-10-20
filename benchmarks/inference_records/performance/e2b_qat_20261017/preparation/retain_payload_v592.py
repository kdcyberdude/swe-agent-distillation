"""Verify every retained native-screen payload and enumerate its exact Git scope."""
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_prefill32768_graph640_mem97_wm3_fd_v583'
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def archive(label,destination):
    queue = QUEUE/label;manifest = read(queue/'job.json');receipt = read(queue/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation') and not manifest['gpus']
    for path,digest in manifest['source_sha256'].items():
        assert sha(Path(path))==digest and sha(queue/'sources'/digest)==digest,path
    destination.mkdir()
    for name in ('job.json','launch.json','receipt.json','log.txt'):
        if (queue/name).exists():shutil.copyfile(queue/name,destination/name)
    for name in ('sources','worker'):shutil.copytree(queue/name,destination/name)
    return dict(label=label,receipt=receipt,source_pins=len(manifest['source_sha256']),
        unique_source_blobs=len(set(manifest['source_sha256'].values())))


if __name__ == '__main__':
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:1]))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    closed = read(PREP/'closed_audit_v583.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    assert read(PREP/'per_gpu_work_v583.json')['passed']
    cpu = archive('adk-e2b-qat-CG640-mem97-wm3-closure-CPU-20261020-v583',PREP/'CPU583')
    other = BASE/'preparation/wm3_graph_coverage_v584'
    coverage_cpu = archive('adk-e2b-qat-wm3-graph-coverage-CPU-20261020-v584',other/'CPU584')
    coverage = read(other/'CPU584/worker/graph_coverage.json');assert coverage['passed']
    shutil.copyfile(other/'CPU584/worker/graph_coverage.json',other/'closed_graph_coverage_v584.json')
    with (other/'CPU_closure_receipt_v592.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True,CPU_archive=coverage_cpu),indent=2)+'\n')
    record = BASE/'runs_native_prefill32768_graph640_mem97_wm3_fd_v583'/Path(closed['run']).name
    (record/'.gitignore').write_text('# Retain exact small frozen actor source archive.\n!prepared_sources/submission.zip\n')
    gpu = read(PREP/'job.json')
    for digest in set(gpu['source_sha256'].values()):assert sha(record/'source_snapshots'/digest)==digest
    index = read(record/'episode_evidence_index.json')
    assert index['attempts']==1677 and index['retained_snapshot_count']==len(index['snapshots'])==3354
    files = set();checks = total = 0
    task_ids = read(ROOT/'benchmarks/task_ids.json')
    for row in index['snapshots']:
        manifest_path = ROOT/row['manifest'];manifest = read(manifest_path)
        assert manifest['source_directory']==row['source_directory']
        assert manifest['snapshot_sha256']==row['snapshot_sha256']
        hashes = {name:item['sha256'] for name,item in manifest['files'].items()}
        assert hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()==manifest['snapshot_sha256']
        if manifest['task_number'] is not None:
            assert task_ids[manifest['task_number']-1]==manifest['instance_id']
        files.add(str(manifest_path.relative_to(ROOT)))
        for name,item in manifest['files'].items():
            digest = hashlib.sha256();size = 0
            for stored in item['stored_paths']:
                path = manifest_path.parent/stored
                assert path.is_relative_to(manifest_path.parent) and path.is_file() and not path.is_symlink()
                with path.open('rb') as stream:
                    while chunk:=stream.read(2**20):digest.update(chunk);size+=len(chunk)
                files.add(str(path.relative_to(ROOT)))
            assert digest.hexdigest()==item['sha256'] and size==item['bytes'],(manifest_path,name)
            checks+=1;total+=size
    for folder in (PREP,record,other):
        files.update(str(path.relative_to(ROOT)) for path in folder.rglob('*') if path.is_file())
    files.add(str(Path(__file__).relative_to(ROOT)))
    output = PREP/'complete_evidence_file_manifest_v592.json'
    files.add(str(output.relative_to(ROOT)))
    result = dict(passed=True,attempts=index['attempts'],snapshots=len(index['snapshots']),
        payload_checks=checks,payload_bytes=total,missing_attempts=[],retained_file_count=len(files),
        CPU_archive=cpu,files=sorted(files),
        scope='All original native583 completed/partial attempt payloads are SHA256/length verified, including ordered large-file parts, manifests, sources, context/initial-load evidence and CPU archives. Generated runtime/model/data/cache bytes remain on Alex. This is preservation, not600s or quality qualification.')
    with output.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ('files','CPU_archive')},indent=2))
