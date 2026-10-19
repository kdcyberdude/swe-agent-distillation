"""Verify completed deletion from the host and restore prior queue admission."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
manifest = json.loads((HERE / 'deletion_manifest.json').read_text())
execution = json.loads((HERE / 'execution.json').read_text())
receipt = json.loads((HERE / 'container_receipt.json').read_text())
assert receipt['exit_code'] == 0 and not execution['errors']
assert execution['completed'] == execution['planned'] == len(manifest['candidates'])
recreated = []
for row in manifest['candidates']:
    path = Path(row['path'])
    if not os.path.lexists(path):
        continue
    current = path.lstat()
    assert (current.st_dev,current.st_ino) != (row['device'],row['inode']), row['path']
    recreated.append(dict(path=str(path),original_inode=row['inode'],new_inode=current.st_ino))
for row in manifest['protected']:
    path = Path(row['path'])
    if row['mutable'] and path.name == 'PAUSED' and not path.exists():
        continue  # A prior verification attempt already restored admission.
    assert path.exists(), path
    if not row['mutable']:
        s = path.lstat()
        assert (s.st_dev,s.st_ino,s.st_mode) == (row['device'],row['inode'],row['mode']), path
backup = json.loads((HERE / 'code_backup_manifest.json').read_text())
for row in backup['preserved_runtime_pin_records']:
    with Path(row['resolved_path']).open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest() == row['sha256']
removed_empty_roots = []
for name in manifest['roots']:
    path = Path(name)
    if name != '/alex/gemma_swe_artifacts':
        if path.exists() and not any(path.iterdir()):
            path.rmdir()
        if not path.exists():
            removed_empty_roots.append(name)
code_pin_checks = []
base = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017/preparation'
for name in ('shared_KV_graphs_v466/job_v467.json','shared_KV_graphs_v466/CPU_job_v468.json',
             'scratch_placement_v423/job.json','scratch_placement_v423/closure_job_v424.json'):
    job = json.loads((base/name).read_text())
    for source,digest in job['source_sha256'].items():
        with Path(source).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest() == digest, source
    code_pin_checks.append(dict(manifest=name,verified=len(job['source_sha256'])))
before = json.loads((HERE / 'queue_before_cleanup.json').read_text())
assert not before['paused']
if (Path('/alex/gemma_swe_artifacts/benchmarks/results/training_perf/gpu_queue')/'PAUSED').exists():
    subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/gpu_queue.py'),
                    'resume'],check=True)
queue = json.loads(subprocess.check_output([str(ROOT/'benchmarks/.venv/bin/python'),
    str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],text=True))
for _ in range(20):
    if not queue['paused']:
        break
    time.sleep(.25)  # The daemon publishes its cached status asynchronously.
    queue = json.loads(subprocess.check_output([str(ROOT/'benchmarks/.venv/bin/python'),
        str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status'],text=True))
assert not queue['paused'] and queue['daemon_pid'] == before['daemon_pid']
disk = shutil.disk_usage('/alex')
report = dict(finished_utc=datetime.now(timezone.utc).isoformat(),passed=True,
    deleted_paths=len(manifest['candidates']),remaining_original_inodes=[],
    newly_recreated_paths_preserved=recreated,
    protected_inputs_and_live_references_preserved=True,source_pin_checks=code_pin_checks,
    empty_roots_removed=removed_empty_roots,queue_admission_restored=True,
    queue_status=queue,before_disk=manifest['before_disk'],
    after_disk=dict(total=disk.total,used=disk.used,free=disk.free),
    reclaimed_bytes=disk.free-manifest['before_disk']['free'],
    disk_metrics_source='Host shutil.disk_usage(/alex). The cleanup container bound only child '
        'directories; its /alex parent was the system filesystem, so disk figures in '
        'cleanup.log/execution.json do not measure Alex. This host receipt supersedes those figures.',
    models_and_datasets_preserved=True,Git_source_snapshot='ddbbf4ded60',
    scope='User-authorized retirement of historical raw run/cache/log/checkpoint/state bytes. '
        'Existing Git evidence remains historical; deleted original tensors/workspaces cannot '
        'be replayed from their old raw paths. Current inputs, code and explicit prepared-job '
        'source-pin dependencies remain; no performance or quality promotion follows.')
(HERE/'verified_completion.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(passed=True,deleted_paths=report['deleted_paths'],
    reclaimed_GiB=round(report['reclaimed_bytes']/2**30,2),free_GiB=round(disk.free/2**30,2),
    queue_admission_restored=True,protected_inputs_preserved=True)))
