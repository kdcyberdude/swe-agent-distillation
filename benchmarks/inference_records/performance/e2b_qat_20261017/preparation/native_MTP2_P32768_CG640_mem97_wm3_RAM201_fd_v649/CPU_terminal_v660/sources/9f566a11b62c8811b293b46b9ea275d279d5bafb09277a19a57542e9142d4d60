"""Retain a terminal profile failure without qualifying work, clocks or timing."""
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'
sys.path.insert(0,str(ROOT/'benchmarks'))
import retain_inference as keep


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    manifest = read(PREP/'job.json');spec = read(PREP/'run_spec.json')
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt = read(queue/'receipt.json')
    assert read(queue/'job.json')==manifest
    runs = sorted(path for path in (Path(spec['prepared'])/'runs').glob('*') if path.is_dir())
    assert len(runs)<=1,'Fresh profile namespace must have at most one run'
    run = runs[0] if runs else Path(spec['prepared'])/'runs'
    record = BASE/'runs_native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649_failure'/(run.name if runs else 'before_run')
    record.mkdir(parents=True,exist_ok=False)
    for name in ('job.json','launch.json','receipt.json','log.txt','descriptor_admission.json'):
        if (queue/name).exists():shutil.copyfile(queue/name,record/name)
    for name,target in [('sources','source_snapshots'),('worker','worker')]:
        if (queue/name).exists():shutil.copytree(queue/name,record/target)
    source_snapshot_errors = [digest for digest in set(manifest['source_sha256'].values())
        if not (queue/'sources'/digest).exists() or sha(queue/'sources'/digest)!=digest]
    artifacts = {str(path):dict(bytes=path.stat().st_size,sha256=sha(path))
        for path in (run/'nsys_capture').rglob('*') if path.is_file()}
    write(record/'nsys_artifact_manifest.json',artifacts)
    native = run/'nsys_capture/native.log'
    if native.exists():shutil.copyfile(native,record/'nsys_native.log')
    for name in ('config.json','summary.json','progress.jsonl','fork_server.log'):
        if (run/name).exists():shutil.copyfile(run/name,record/name)
    if 'actor_stderr.log' not in keep.FILES:keep.FILES+=('actor_stderr.log',)
    attempts = sorted(path for path in (run/'prior_attempts').glob('*/*') if path.is_dir())
    attempts += sorted(path for path in (run/'episodes').glob('*') if path.is_dir())
    snapshots = {}
    for source in attempts:
        retained = keep.retain_episode(source)
        candidates = [retained] if retained else []
        if source.is_relative_to(run/'prior_attempts'):
            address = hashlib.sha256(str((run/'episodes'/source.parent.name).resolve()).encode()).hexdigest()[:16]
            candidates += [path.parent for path in (ROOT/'benchmarks/inference_records/episodes/external'/address).glob('*/retention_manifest.json')]
        for directory in candidates:
            path = directory/'retention_manifest.json';data = read(path)
            snapshots[str(path.relative_to(ROOT))] = dict(manifest=str(path.relative_to(ROOT)),
                **{key:data[key] for key in ('source_directory','snapshot_sha256','instance_id','task_number','status')})
    write(record/'episode_evidence_index.json',dict(attempts=len(attempts),
        retained_snapshot_count=len(snapshots),snapshots=list(snapshots.values()),
        scope='Terminal failed/partial profile retention only; original and archived attempts retained byte-exact.'))
    window = read(run/'performance/window.json') if (run/'performance/window.json').exists() else None
    write(record/'context_occupancy_audit.json',dict(context_ceiling=32768,original_window=window,
        usage_aggregation_available=False,scope='Raw provider/context records retained; this failure path does not infer context occupancy or completed-work statistics.'))
    write(PREP/'closed_failure_v651.json',dict(retention_only=True,receipt=receipt,run=str(run),
        record=str(record),retained_attempts=len(attempts),retained_snapshots=len(snapshots),
        source_snapshot_errors=source_snapshot_errors,nsys_artifact_count=len(artifacts),
        original_positive_audit_sha256=sha(BASE/'preparation/retain_and_audit_RAM201_v650.py'),
        performance_qualified=False,quality_qualified=False,qualified_MFU_pct=None,
        scope='Failure evidence preserved without ledger repair, clock/timing attribution or positive qualification.'))
    audit = SimpleNamespace(RUN=run,RECORD=record)
    print(json.dumps(dict(retained_attempts=len(attempts),retained_snapshots=len(snapshots),retention_only=True)))
